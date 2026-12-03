import gc
import os
import time
import weakref
import tracemalloc

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr

from muse.synthesis import _backends
from muse.synthesis.synthesis import vdem_synthesis
from muse.tests.helpers import fake_density_response
from muse.transforms.transforms import reshape_x_to_slit_step
from muse.variables import DEFAULTS_MUSE


def _mps_available() -> bool:
    try:
        import torch  # NOQA: PLC0415
    except ImportError:
        return False
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def test_vdem_synthesis(response, raster) -> None:
    detector_response = vdem_synthesis(raster, response)
    assert isinstance(detector_response.flux.data, np.ndarray)
    # A response read with chunked=True keeps the flux lazy next to an in-memory raster.
    assert isinstance(vdem_synthesis(raster, response.chunk({"logT": 1})).flux.data, da.Array)
    assert set(detector_response.data_vars) == {"flux"}
    assert dict(detector_response.sizes) == {
        "y": 32,
        "step": DEFAULTS_MUSE.steps_per_raster_SG,
        "line": 7,
        "detector_x_pixel": 32,
    }
    assert np.isfinite(detector_response.flux).all()
    assert detector_response.flux.attrs["units"] == "ph / s"
    # The history of the raster, then this call; the format of an entry is tested with add_history.
    assert [entry.split("(")[0] for entry in detector_response.attrs["history"]] == [
        "reshape_x_to_slit_step",
        "vdem_synthesis",
    ]


def test_vdem_synthesis_rechunks_contracted_dims_to_single_chunk(response, raster) -> None:
    # Operands chunked along the contracted dims (e.g. a response read with
    # chunked=True, whose files store logT chunks of 1) must be rechunked before
    # the einsum: da.einsum otherwise pairs every chunk of one operand with
    # every chunk of the other, exploding the task graph and peak memory.
    eager = vdem_synthesis(raster, response)
    lazy = vdem_synthesis(
        raster.chunk({"logT": 1, "doppler_velocity": 2}),
        response.chunk({"line": 1, "logT": 1, "doppler_velocity": 2}),
    )

    # ~309 tasks with the rechunk in place; deleting _single_chunk_over on either
    # operand pairs chunks instead (960+ tasks), so bound the graph structurally.
    assert len(dict(lazy.flux.data.__dask_graph__())) < 600
    np.testing.assert_allclose(lazy.flux.compute().values, eager.flux.values, rtol=1e-12)


def _coordless_inputs() -> tuple[xr.Dataset, xr.Dataset]:
    raster = xr.Dataset(
        {"vdem": (("logT", "doppler_velocity", "y"), np.arange(1.0, 9.0).reshape(2, 2, 2), {"units": "cm-5"})}
    )
    response = xr.Dataset(
        {
            "detector_response": (
                ("line", "doppler_velocity", "logT"),
                [[[1.0, 0.0], [0.0, 1.0]], [[0.0, 2.0], [3.0, 0.0]]],
                {"units": "cm5"},
            )
        },
        coords={
            "line_wavelength": ("line", [100.0, 200.0], {"units": "Angstrom"}),
            "detector_wavelength": ("line", [100.0, 200.0], {"units": "Angstrom"}),
        },
    )
    return raster, response


def test_vdem_synthesis_contracts_values() -> None:
    raster, response = _coordless_inputs()

    result = vdem_synthesis(raster, response, sum_over=("logT", "doppler_velocity"))

    assert result.flux.dims == ("y", "line")
    np.testing.assert_array_equal(result.flux, [[8.0, 19.0], [10.0, 24.0]])
    # Index coordinates even for coordinate-less inputs, so .sel(line=...) and index-aligned merges work.
    assert {"y", "line"} <= set(result.xindexes)


def test_vdem_synthesis_rejects_misaligned_contraction_coordinates(response, raster) -> None:
    response = response.assign_coords(logT=response.logT.copy(data=response.logT.values + 1e-9))

    with pytest.raises(ValueError, match="align_response_and_vdem"):
        vdem_synthesis(raster, response)


def test_vdem_synthesis_compares_the_shared_axes_in_one_unit() -> None:
    raster, response = _coordless_inputs()
    raster = raster.assign_coords(
        logT=("logT", [6.0, 7.0], {"units": "dex(K)"}),
        doppler_velocity=("doppler_velocity", [0.0, 100.0], {"units": "km/s"}),
    )
    sum_over = ("logT", "doppler_velocity")
    matched = response.assign_coords(raster.coords)
    expected = vdem_synthesis(raster, matched, sum_over=sum_over)

    same_grids = response.assign_coords(
        logT=("logT", [1e6, 1e7], {"units": "K"}), doppler_velocity=("doppler_velocity", [0.0, 1e5], {"units": "m/s"})
    )
    np.testing.assert_array_equal(vdem_synthesis(raster, same_grids, sum_over=sum_over).flux, expected.flux)
    with pytest.raises(ValueError, match="align_response_and_vdem"):
        vdem_synthesis(
            raster,
            same_grids.assign_coords(doppler_velocity=("doppler_velocity", [0.0, 100.0], {"units": "m/s"})),
            sum_over=sum_over,
        )
    with pytest.raises(ValueError, match=r"response\.doppler_velocity must define units"):
        vdem_synthesis(raster, matched.assign_coords(doppler_velocity=[0.0, 100.0]), sum_over=sum_over)


def test_vdem_synthesis_rejects_one_sided_index_coordinates(response, raster) -> None:
    # A shared dim indexed on one input only bypasses join="exact" and would
    # contract positionally against unordered labels; it must fail loudly.
    bare = response.drop_vars("logT")

    with pytest.raises(ValueError, match="'logT' has an index coordinate on only one input"):
        vdem_synthesis(raster, bare)


def test_vdem_synthesis_keeps_conflicting_coords_from_raster_except_on_response_only_dims(response, raster) -> None:
    # A coord both inputs carry with different values must survive with the
    # raster's value (pre-refactor behavior), not silently vanish.
    raster = raster.assign_coords(instrument="muse-raster")
    response = response.assign_coords(instrument="muse-response")

    result = vdem_synthesis(raster, response)

    assert str(result.instrument.values) == "muse-raster"
    # One slit of the raster keeps slit as a scalar coord; the kept slit axis of the response owns it.
    one_slit = vdem_synthesis(raster.isel(slit=3), response.isel(slit=[3]), sum_over=("logT", "doppler_velocity"))
    np.testing.assert_array_equal(one_slit.slit, response.slit[[3]])


def test_vdem_synthesis_torch_backend_matches_numpy(response, raster) -> None:
    pytest.importorskip("torch")
    numpy_flux = vdem_synthesis(raster, response, backend="numpy").flux
    accel_flux = vdem_synthesis(raster, response, backend="torch").flux

    assert isinstance(accel_flux.data, np.ndarray)
    np.testing.assert_allclose(accel_flux.values, numpy_flux.values, rtol=1e-4)


def test_vdem_synthesis_torch_in_chunks_matches_one_product(response, raster, monkeypatch) -> None:
    """
    An inverted VDEM has slit before y; slit is shared with the response, so the product is
    cut along y: in chunks of three rows, and a row at a time below a budget of one row.
    """
    pytest.importorskip("torch")
    # slit stays in the output, so it is a candidate chunk axis that the response shares
    sum_over = ("logT", "doppler_velocity")
    expected = vdem_synthesis(raster, response, sum_over=sum_over, backend="torch").flux
    slit_first = raster.transpose("logT", "doppler_velocity", "slit", "y", "step")
    per_row = 8 * (slit_first.vdem.size + expected.size) // slit_first.sizes["y"]
    for budget in (3 * per_row, 1):
        monkeypatch.setattr(_backends, "_CHUNK_BYTES", budget)
        result = vdem_synthesis(slit_first, response, sum_over=sum_over, backend="torch").flux
        np.testing.assert_allclose(
            result.transpose(*expected.dims).values, expected.values, rtol=1e-5, atol=1e-6 * float(abs(expected).max())
        )


def test_torch_einsum_chunks_are_the_product_of_torch_einsum_left_on_the_device() -> None:
    """
    For a caller that reduces the product where it is made: each a tensor, and a row at
    a time under a ``max_bytes`` below one row, as a chunk is never less.
    """
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    vdem, detector_response = rng.random((3, 4, 5)), rng.random((2, 3, 4, 6))
    subscripts = ([0, 1, 2], [3, 0, 1, 4], [2, 3, 4])
    expected = _backends.torch_einsum(vdem, detector_response, *subscripts)
    shape, chunks = _backends.torch_einsum_chunks(vdem, detector_response, *subscripts, max_bytes=1)
    chunks = list(chunks)
    assert shape == expected.shape
    assert [index[0] for index, _ in chunks] == [slice(row, row + 1) for row in range(5)]
    for index, chunk in chunks:
        assert isinstance(chunk, torch.Tensor)
        np.testing.assert_allclose(chunk.numpy(), expected[index], rtol=1e-6)


def test_torch_einsum_chunks_let_go_of_each_chunk_before_making_the_next(monkeypatch) -> None:
    """
    Else a caller that lets go of a chunk on the device still holds two at the next.
    """
    torch = pytest.importorskip("torch")
    einsum, made, alive = torch.einsum, [], []

    def tracked_einsum(*args):
        alive.append(sum(product() is not None for product in made))
        made.append(weakref.ref(product := einsum(*args)))
        return product

    monkeypatch.setattr(torch, "einsum", tracked_einsum)
    rng = np.random.default_rng(0)
    _, chunks = _backends.torch_einsum_chunks(
        rng.random((3, 4, 5)), rng.random((2, 3, 4, 6)), [0, 1, 2], [3, 0, 1, 4], [2, 3, 4], max_bytes=1
    )
    for _index, chunk in chunks:
        del chunk
    assert alive == [0] * 5


def _pretend_accelerator(monkeypatch, torch) -> None:
    # The accelerator branch needs no accelerator: the tensors stay on the CPU, so this runs where CUDA and MPS skip.
    monkeypatch.setattr(_backends, "_resolve_device", torch.device)
    monkeypatch.setattr(_backends, "_empty_device_cache", lambda _device: None)
    monkeypatch.setattr(torch.Tensor, "to", lambda tensor, _device: tensor)


@pytest.mark.parametrize(
    ("device", "pretend"),
    [("cpu", False), ("cuda", True), ("mps", True), pytest.param("cuda", False, marks=pytest.mark.cuda)],
    ids=["cpu", "pretend-cuda", "pretend-mps", "cuda"],
)
def test_torch_einsum_chunks_do_not_follow_the_free_memory(device, pretend, monkeypatch, caplog) -> None:
    """
    The chunk size changes float32 sums, so the same inputs are cut by the budget alike
    whatever memory is free, as long as it holds a chunk.
    """
    torch = pytest.importorskip("torch")
    if pretend:
        _pretend_accelerator(monkeypatch, torch)
    elif device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    rng = np.random.default_rng(0)
    vdem, detector_response = rng.random((3, 4, 5)), rng.random((2, 3, 4, 6))
    subscripts = ([0, 1, 2], [3, 0, 1, 4], [2, 3, 4])
    monkeypatch.setattr(_backends, "_CHUNK_BYTES", 3 * 192)  # three of the five rows of 192 bytes
    cuts = []
    # Even half of 4096 bytes holds four rows next to the response of 1152: sized by it, they would be cut there.
    for free in (4096, 10**12):
        monkeypatch.setattr(_backends, "_available_memory_bytes", lambda _device, free=free: free)
        _, chunks = _backends.torch_einsum_chunks(vdem, detector_response, *subscripts, device, host=True)
        cuts.append([index[0] for index, _ in chunks])
    assert cuts[0] == cuts[1] == [slice(0, 3), slice(3, 5)]
    assert "may differ" not in caplog.text


def test_torch_einsum_chunks_on_the_cpu_keep_within_half_the_free_host_memory(monkeypatch, caplog) -> None:
    """
    With a warning, as the CPU sums change with the chunk size too, and a row at a time
    with no memory free, as the host pages rather than failing.
    """
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    vdem, detector_response = rng.random((3, 4, 5)), rng.random((2, 3, 4, 6))
    # Five rows of 192 bytes and a response of 1152 bytes: two rows, and none.
    for free, starts, rows in ((2 * (2 * 192 + 1152), [0, 2, 4], 2), (1, [0, 1, 2, 3, 4], 1)):
        monkeypatch.setattr(_backends, "_available_memory_bytes", lambda _device, free=free: free)
        caplog.clear()
        _, chunks = _backends.torch_einsum_chunks(vdem, detector_response, [0, 1, 2], [3, 0, 1, 4], [2, 3, 4])
        assert [index[0].start for index, _ in chunks] == starts
        assert [record.levelname for record in caplog.records if "may differ" in record.getMessage()] == ["WARNING"]
        assert f"it runs in chunks of {rows} rows" in caplog.text


def test_torch_einsum_gives_an_empty_product_for_a_vdem_without_rows() -> None:
    pytest.importorskip("torch")
    product = _backends.torch_einsum(np.empty((3, 4, 0)), np.ones((2, 3, 4, 6)), [0, 1, 2], [3, 0, 1, 4], [2, 3, 4])
    assert product.shape == (0, 2, 6)


# MPS keeps half of its free memory spare.
@pytest.mark.parametrize(("device", "margin"), [("cuda", 1), ("mps", 2)])
def test_torch_einsum_chunks_on_a_full_accelerator_fall_back_to_smaller_chunks_with_a_warning(
    device, margin, monkeypatch, caplog
) -> None:
    """
    Down to one row, with one warning a call as the float32 sums may change, and refused
    below it.
    """
    _pretend_accelerator(monkeypatch, pytest.importorskip("torch"))
    rng = np.random.default_rng(0)
    vdem, detector_response = rng.random((3, 4, 5)), rng.random((2, 3, 4, 6))
    subscripts = ([0, 1, 2], [3, 0, 1, 4], [2, 3, 4])
    expected = np.einsum(vdem, subscripts[0], detector_response, subscripts[1], subscripts[2])
    # Five rows of 192 bytes and a response of 1152 bytes: room for two rows, then one, then none.
    for rows, starts in ((2, [0, 2, 4]), (1, [0, 1, 2, 3, 4])):
        free = margin * (rows * 192 + 1152)
        monkeypatch.setattr(_backends, "_available_memory_bytes", lambda _device, free=free: free)
        caplog.clear()
        _, chunks = _backends.torch_einsum_chunks(vdem, detector_response, *subscripts, device, host=True)
        chunks = list(chunks)
        assert [index[0].start for index, _ in chunks] == starts
        np.testing.assert_allclose(np.concatenate([chunk for _, chunk in chunks]), expected, rtol=1e-6)
        assert [record.levelname for record in caplog.records if "may differ" in record.getMessage()] == ["WARNING"]
        assert f"for chunks of 5 rows and the response, but {free / 1e9:.2f} GB is free" in caplog.text
        assert f"it runs in chunks of {rows} rows" in caplog.text
    monkeypatch.setattr(_backends, "_available_memory_bytes", lambda _device: margin * (192 + 1152) - 1)
    with pytest.raises(MemoryError, match="does not fit next to the response"):
        _backends.torch_einsum_chunks(vdem, detector_response, *subscripts, device, host=True)


@pytest.mark.skipif(not _mps_available(), reason="no MPS device")
def test_vdem_synthesis_torch_on_mps_refuses_a_budget_below_one_row(response, raster, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 1)
    with pytest.raises(MemoryError, match="does not fit"):
        vdem_synthesis(raster, response, device="mps", backend="torch")


@pytest.mark.cuda
def test_vdem_synthesis_torch_on_cuda_refuses_a_budget_below_one_row(response, raster, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device=None: (1, 2**40))
    with pytest.raises(MemoryError, match="does not fit"):
        vdem_synthesis(raster, response, device="cuda", backend="torch")


@pytest.mark.skipif(not _mps_available(), reason="no MPS device")
def test_vdem_synthesis_torch_on_mps_refuses_an_all_zero_product(response, raster, monkeypatch) -> None:
    """
    Metal returns zeros instead of raising when it runs out of memory; the synthesis
    must not pass them on.
    """
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch, "einsum", lambda *_args, **_kwargs: torch.zeros(1, device="mps"))
    with pytest.raises(RuntimeError, match="all zero"):
        vdem_synthesis(raster, response, device="mps", backend="torch")


@pytest.mark.skipif(not _mps_available(), reason="no MPS device")
def test_vdem_synthesis_torch_on_mps_empties_the_cache_before_sizing_its_chunks(response, raster, monkeypatch) -> None:
    """
    The MPS allocator's cached blocks count as allocated, so a solve run just before
    would leave no budget.
    """
    torch = pytest.importorskip("torch")
    calls = []
    measure = _backends._available_memory_bytes
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("emptied"))
    monkeypatch.setattr(_backends, "_available_memory_bytes", lambda device: calls.append("sized") or measure(device))
    vdem_synthesis(raster, response, device="mps", backend="torch")
    assert calls[:2] == ["emptied", "sized"]


@pytest.mark.cuda
def test_vdem_synthesis_torch_on_cuda_empties_the_cache_before_sizing_its_chunks(response, raster, monkeypatch) -> None:
    """
    The CUDA allocator keeps the blocks a solve reserved, which mem_get_info counts as
    used.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    calls = []
    measure = _backends._available_memory_bytes
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("emptied"))
    monkeypatch.setattr(_backends, "_available_memory_bytes", lambda device: calls.append("sized") or measure(device))
    vdem_synthesis(raster, response, device="cuda", backend="torch")
    assert calls[:2] == ["emptied", "sized"]


@pytest.mark.performance
def test_vdem_synthesis_performance_regression(response, raster) -> None:
    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.skip("performance baselines need an uncontended machine; rerun with -n 0")
    response = response.isel(detector_x_pixel=np.arange(1024) % response.sizes["detector_x_pixel"]).assign_coords(
        detector_x_pixel=np.arange(1024)
    )
    # Untraced baselines (2026-08-14, threads scheduler pinned to 4 workers):
    # numpy 0.03 s/146 MiB, dask 0.19 s/514 MiB, chunked-response 0.14 s/508 MiB.
    # Limits are deliberately wide for shared CI runners; graph-shape regressions are
    # caught structurally by test_vdem_synthesis_rechunks_contracted_dims_to_single_chunk.
    cases = {
        "numpy": (raster, response, 1.0, 300),
        "dask": (raster.chunk({"logT": 5, "step": 4}), response, 2.0, 1024),
        "chunked-response": (
            raster.chunk({"step": 4}),
            response.chunk({"logT": 1, "doppler_velocity": 2}),
            2.0,
            1024,
        ),
    }

    for name, (case_raster, case_response, max_seconds, max_peak_mib) in cases.items():
        with dask.config.set(scheduler="threads", num_workers=4):
            vdem_synthesis(case_raster, case_response).flux.compute()  # warm caches and imports
            gc.collect()
            start = time.perf_counter()
            vdem_synthesis(case_raster, case_response).flux.compute()
            elapsed = time.perf_counter() - start
            gc.collect()
            tracemalloc.start()  # traced separately: tracing inflates wall-clock ~1.3x
            try:
                vdem_synthesis(case_raster, case_response).flux.compute()
                peak_mib = tracemalloc.get_traced_memory()[1] / 1024**2
            finally:
                tracemalloc.stop()

        assert elapsed < max_seconds, f"{name} synthesis took {elapsed:.2f} s (limit {max_seconds:.2f} s)"
        assert peak_mib < max_peak_mib, f"{name} synthesis peaked at {peak_mib:.0f} MiB (limit {max_peak_mib} MiB)"


def test_vdem_synthesis_accepts_generic_wavelength_space_names(response, vdem) -> None:
    # A slit-less response with the create_spectral_response vocabulary synthesizes
    # with default arguments: names are renamed and slit is dropped from sum_over.
    single_slit = response.isel(slit=0, drop=True)
    generic = single_slit.rename(
        {
            "detector_response": "spectral_response",
            "detector_wavelength": "wavelength_grid",
        }
    )

    canonical = vdem_synthesis(vdem, single_slit, sum_over=("logT", "doppler_velocity"))
    accepted = vdem_synthesis(vdem, generic)

    xr.testing.assert_identical(accepted.flux, canonical.flux)
    assert accepted.attrs["sum_over"] == ["logT", "doppler_velocity"]


def test_vdem_synthesis_rejects_unknown_sum_over_dim(response, raster) -> None:
    with pytest.raises(ValueError, match=r"'bogus' is not a response dimension"):
        vdem_synthesis(raster, response, sum_over=("bogus",))


def test_vdem_synthesis_rejects_the_legacy_vdop_axis(response, raster) -> None:
    # A stray vdop is not in sum_over, so einsum would carry it into the output and contract
    # the other input's doppler_velocity alone: no error, wrong flux. It must fail loudly.
    with pytest.raises(ValueError, match=r"vdem uses the legacy 'vdop' dimension"):
        vdem_synthesis(raster.rename(doppler_velocity="vdop"), response)
    # read_response keeps the vdop of a legacy response file
    with pytest.raises(ValueError, match=r"response uses the legacy 'vdop' dimension"):
        vdem_synthesis(raster, response.rename(doppler_velocity="vdop"))


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("raster_without_slit", "response has a slit dimension"),
        ("response_without_slit", "vdem has a slit dimension but response does not"),
        ("wavelength_response_without_slit", "vdem has a slit dimension but response does not"),
    ],
)
def test_vdem_synthesis_rejects_mismatched_slit_dimensions(response, raster, case, match) -> None:
    # A spectrograph response and its raster have the slit axis on both sides or on neither; contracting
    # a multi-slit response against a raster that has no slit axis is not a meaningful synthesis.
    if case == "raster_without_slit":
        raster = raster.isel(slit=0, drop=True)
    else:
        response = response.isel(slit=0, drop=True)
    if case == "wavelength_response_without_slit":
        # the shape create_spectral_response returns: no slit, and the spectral axis in wavelength space
        response = response.rename(detector_x_pixel="wavelength_bin")

    with pytest.raises(ValueError, match=match):
        vdem_synthesis(raster, response)


def test_vdem_synthesis_images_each_slit_position_with_an_imager_response(response, raster, vdem) -> None:
    # An imager response has no slit and no spectral axis, as map_response_to_ci_detector returns it.
    imager = response.isel(slit=0, detector_x_pixel=0, drop=True)

    out = vdem_synthesis(raster, imager)

    # The same image as synthesizing the field in x and y and putting it on the raster afterwards.
    expected = reshape_x_to_slit_step(vdem_synthesis(vdem, imager))
    assert set(out.flux.dims) == {"step", "slit", "y", "line"}
    xr.testing.assert_allclose(out.flux.transpose(*expected.flux.dims), expected.flux)


def test_vdem_synthesis_requires_detector_wavelength_only_while_slit_is_kept(response, raster) -> None:
    response = response.reset_coords("detector_wavelength")

    with pytest.raises(ValueError, match=r"response\.detector_wavelength is missing"):
        vdem_synthesis(raster, response, sum_over=("logT", "doppler_velocity"))
    assert "detector_wavelength" not in vdem_synthesis(raster, response).coords


def test_vdem_synthesis_converts_wavelength_coords_to_angstrom(response, raster) -> None:
    response_nm = response.assign_coords(
        line_wavelength=response.line_wavelength / 10.0,
        detector_wavelength=response.detector_wavelength / 10.0,
    )
    response_nm.line_wavelength.attrs["units"] = "nm"
    response_nm.detector_wavelength.attrs["units"] = "nm"

    detector_response = vdem_synthesis(raster, response_nm, sum_over=("logT", "doppler_velocity"))

    np.testing.assert_allclose(detector_response.line_wavelength.values, response.line_wavelength.values)
    np.testing.assert_allclose(detector_response.detector_wavelength.values, response.detector_wavelength.values)
    assert detector_response.line_wavelength.attrs["units"] == "Angstrom"
    assert detector_response.detector_wavelength.attrs["units"] == "Angstrom"


@pytest.mark.cuda
def test_vdem_synthesis_cuda_matches_cpu(response, raster) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    cpu = vdem_synthesis(raster, response)
    gpu = vdem_synthesis(raster, response, device="cuda:0", backend="torch")
    np.testing.assert_allclose(gpu.flux.values, cpu.flux.values, rtol=1e-5, atol=1e-6)


def test_vdem_synthesis_requires_units(response, raster) -> None:
    with pytest.raises(ValueError, match=r"response\.detector_response is missing"):
        vdem_synthesis(raster, response.drop_vars("detector_response"))
    del raster.vdem.attrs["units"]

    with pytest.raises(ValueError, match=r"vdem\.vdem must define units"):
        vdem_synthesis(raster, response)


@pytest.mark.parametrize(("lazy", "dtype"), [(True, float), (False, int)])
def test_vdem_synthesis_interpolates_the_response_linearly_in_log_density(vdem, lazy, dtype) -> None:
    # An integer VDEM still gets fractional plane weights.
    vdem, response = vdem.astype(dtype), fake_density_response()
    # Over logT, y and x only, from below the grid of 8-12 dex(1/cm3) to above it; in dex(1/cm3) when lazy, else m^-3.
    log_density = xr.DataArray(
        np.random.default_rng(0).uniform(7.5, 12.5, (vdem.sizes["logT"], vdem.sizes["y"], vdem.sizes["x"])),
        dims=("logT", "y", "x"),
        coords={"logT": vdem.logT, "y": vdem.y, "x": vdem.x},
    )
    density = (
        log_density.assign_attrs(units="dex(1 / cm3)") if lazy else (1e6 * 10**log_density).assign_attrs(units="1 / m3")
    )

    with dask.config.set(scheduler=lambda *_, **__: pytest.fail("computed while building the flux")):
        flux = vdem_synthesis(vdem.chunk({"x": 100}) if lazy else vdem, response, density=density).flux

    # The response is the imager's times logD, so linear interpolation gives it times the clipped log density.
    imager = response.detector_response.isel(logD=0, drop=True) / response.logD.values[0]
    expected = xr.dot(vdem.vdem * log_density.clip(8, 12), imager, dim=["logT", "doppler_velocity"])
    assert isinstance(flux.data, da.Array) == lazy
    np.testing.assert_allclose(flux.transpose(*expected.dims).values, expected.values, rtol=1e-12)


@pytest.mark.parametrize(("log_density", "plane"), [(7.0, 8.0), (8.0, 8.0), (9.75, 9.75), (12.0, 12.0), (13.0, 12.0)])
def test_vdem_synthesis_takes_one_density_for_every_bin(vdem, log_density, plane) -> None:
    # Without dimensions: below the grid of 8-12 dex(1/cm3), on it and above it.
    response = fake_density_response()
    density = xr.DataArray(10.0**log_density, attrs={"units": "cm-3"})

    flux = vdem_synthesis(vdem, response, density=density).flux

    # The response is the imager's times logD, so the flux is the imager's times the clipped log density.
    imager = response.detector_response.isel(logD=0, drop=True) / response.logD.values[0]
    expected = plane * xr.dot(vdem.vdem, imager, dim=["logT", "doppler_velocity"])
    np.testing.assert_allclose(flux.transpose(*expected.dims).values, expected.values, rtol=1e-12)


def test_vdem_synthesis_interpolates_between_the_density_planes_either_side(vdem) -> None:
    response = fake_density_response()
    imager = response.detector_response.isel(logD=0, drop=True) / response.logD.values[0]
    # On the unsorted logD of 10.5, 8, 12 and 9 and not linear in it, so only the planes either side give the scale.
    planes = xr.DataArray([4.0, 1.0, 9.0, 3.0], dims="logD")
    response = response.assign(detector_response=(imager * planes).assign_attrs(response.detector_response.attrs))
    on_y = {"dims": "y", "coords": {"y": vdem.y}}
    density = xr.DataArray(10.0 ** np.resize([8.5, 9.0, 9.75, 11.25], vdem.sizes["y"]), attrs={"units": "cm-3"}, **on_y)

    flux = vdem_synthesis(vdem, response, density=density).flux

    scale = xr.DataArray(np.resize([2.0, 3.0, 3.5, 6.5], vdem.sizes["y"]), **on_y)
    expected = xr.dot(vdem.vdem * scale, imager, dim=["logT", "doppler_velocity"])
    np.testing.assert_allclose(flux.transpose(*expected.dims).values, expected.values, rtol=1e-12)


def test_vdem_synthesis_orders_the_planes_by_density_whatever_the_unit_of_logd(vdem) -> None:
    # A magnitude falls as the density rises, so the stored order is the reverse of the density's.
    response = fake_density_response()
    in_magnitudes = response.assign_coords(logD=("logD", -2.5 * response.logD.values, {"units": "mag(1 / cm3)"}))
    density = xr.DataArray(
        10.0 ** np.resize([7.5, 8.5, 9.0, 9.75, 11.25, 12.5], vdem.sizes["y"]),
        dims="y",
        coords={"y": vdem.y},
        attrs={"units": "cm-3"},
    )

    xr.testing.assert_allclose(
        vdem_synthesis(vdem, in_magnitudes, density=density).flux,
        vdem_synthesis(vdem, response, density=density).flux,
    )


def test_vdem_synthesis_gives_the_end_planes_for_a_float32_density_at_or_beyond_the_range(vdem) -> None:
    # In float32, 7.7 rounds down and 11.1 up, so the log of a float32 density at an end of this grid lies outside it.
    grid = xr.DataArray([7.7, 11.1], dims="logD", attrs={"units": "dex(1 / cm3)"})
    response = fake_density_response().isel(logD=[1, 2]).assign_coords(logD=grid)  # the imager's times 8 and 12
    on_y = {"dims": "y", "coords": {"y": vdem.y}}
    ends = np.array([1e7, 10**7.7, 10**11.1, 1e12], dtype=np.float32)
    density = xr.DataArray(np.resize(ends, vdem.sizes["y"]), attrs={"units": "cm-3"}, **on_y)

    flux = vdem_synthesis(vdem, response, density=density).flux

    imager = fake_density_response().detector_response.isel(logD=1, drop=True) / 8.0
    scale = xr.DataArray(np.resize([8.0, 8.0, 12.0, 12.0], vdem.sizes["y"]), **on_y)
    expected = xr.dot(vdem.vdem * scale, imager, dim=["logT", "doppler_velocity"])
    np.testing.assert_allclose(flux.transpose(*expected.dims).values, expected.values, rtol=1e-6)


@pytest.mark.parametrize("planes", [[1], [1, 3], [1, 3, 0], [0, 1, 2, 3]])
def test_vdem_synthesis_drops_a_response_coordinate_along_logd_with_a_density(vdem, planes) -> None:
    # An odd number of planes let one plane's coordinate through.
    response = fake_density_response()
    peak = xr.DataArray(np.outer(response.logD.values, np.ones(response.sizes["line"])), dims=("logD", "line"))
    response = response.assign_coords(peak=peak).isel(logD=planes)
    density = xr.DataArray(np.full(vdem.sizes["y"], 1e9), dims="y", coords={"y": vdem.y}, attrs={"units": "cm-3"})

    assert "peak" not in vdem_synthesis(vdem, response, density=density).coords


def test_vdem_synthesis_keeps_the_density_axis_of_the_response_without_a_density(vdem) -> None:
    response = fake_density_response()

    flux = vdem_synthesis(vdem, response).flux

    expected = xr.dot(vdem.vdem, response.detector_response, dim=["logT", "doppler_velocity"])
    np.testing.assert_allclose(flux.transpose(*expected.dims).values, expected.values, rtol=1e-12)
    np.testing.assert_array_equal(flux.logD.values, response.logD.values)


def test_vdem_synthesis_adds_nothing_from_bins_without_emission(vdem) -> None:
    # In float32, which the flux keeps.
    vdem, response = vdem.astype("float32"), fake_density_response().astype("float32")
    # No density where there is no emission, as its weighted mean density is 0/0, and 0 in one emitting bin.
    density = xr.full_like(vdem.vdem, 1e10).where(vdem.vdem != 0)
    density[{"logT": 4, "doppler_velocity": 4, "y": 3, "x": 100}] = 0

    synthesis = vdem_synthesis(vdem, response, density=density.assign_attrs(units="cm-3", history=["make_density()"]))

    # The response is the imager's times logD, so at 1e10 cm^-3 the flux is 10 times the imager's.
    imager = response.detector_response.isel(logD=0, drop=True) / response.logD.values[0]
    expected = 10 * xr.dot(vdem.vdem, imager, dim=["logT", "doppler_velocity"])
    expected[{"y": 3, "x": 100}] = np.nan
    assert synthesis.flux.dtype == np.float32
    np.testing.assert_allclose(synthesis.flux.transpose(*expected.dims).values, expected.values, rtol=1e-5)
    # The density's lineage, then this call.
    assert [entry.split("(")[0] for entry in synthesis.attrs["history"]] == ["make_density", "vdem_synthesis"]


def test_vdem_synthesis_rejects_a_density_that_does_not_fit(vdem) -> None:
    response = fake_density_response()
    density = xr.DataArray(np.full(vdem.sizes["x"], 1e10), dims="x", coords={"x": vdem.x}, attrs={"units": "cm-3"})
    for case_vdem, case_density, case_response, match in (
        (vdem, density.assign_attrs(units="K"), response, "density units must be convertible"),
        (vdem, density.expand_dims(z=2), response, "must be among those of vdem.vdem"),
        (vdem, density.assign_coords(x=density.x + 1), response, "^cannot align"),
        (vdem, density.drop_vars("x"), response, "'x' has an index coordinate on only one input"),
        (vdem, density, response.isel(logD=0, drop=True), "'logD' is not a response dimension"),
        (vdem, density, response.isel(logD=[0, 1, 1, 2]), r"response\.logD repeats a density"),
        # A density-resolved VDEM carries its density in logD.
        (vdem.expand_dims(logD=response.logD), density, response, r"vdem\.vdem already has a logD axis"),
    ):
        with pytest.raises(ValueError, match=match):
            vdem_synthesis(case_vdem, case_response, density=case_density)


def test_vdem_synthesis_gives_nan_for_an_invalid_density_on_a_single_plane() -> None:
    vdem, response = _coordless_inputs()
    grid = xr.DataArray([9.0], dims="logD", attrs={"units": "dex(1/cm3)"})
    response = response.expand_dims(logD=grid).assign_coords(logD=grid)
    density = xr.DataArray([np.nan, -1.0], dims="y", attrs={"units": "cm-3"})
    assert vdem_synthesis(vdem, response, density=density).flux.isnull().all()
