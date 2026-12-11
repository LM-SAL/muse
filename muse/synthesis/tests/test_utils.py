import dask.array as dask_array
import numpy as np
import pytest
import xarray as xr

import astropy.units as u

import muse.synthesis.utils as synthesis_utils
from muse.synthesis.synthesis import vdem_synthesis


def _spectrum(response, raster):
    # Keep slit so detector_wavelength survives, then add the Doppler coordinate moments require.
    spectrum = vdem_synthesis(raster, response, sum_over=("logT", "doppler_velocity"))
    return synthesis_utils.wavelength_to_doppler(spectrum)


def _tiny_response():
    line_wavelength = np.array([108.355, 171.073])
    detector_wavelength = np.array([[108.0, 108.355, 108.7], [170.6, 171.073, 171.5]])
    ds = xr.Dataset()
    ds = ds.assign_coords(
        line_wavelength=("line", line_wavelength),
        detector_wavelength=(("line", "detector_x_pixel"), detector_wavelength),
    )
    ds.line_wavelength.attrs["units"] = "Angstrom"
    ds.detector_wavelength.attrs["units"] = "Angstrom"
    return ds


def _tiny_moment_spectrum():
    return xr.Dataset(
        data_vars={
            "flux": (
                ("detector_x_pixel",),
                [1.0, 2.0, 10.0, 4.0, 1.0],
                {"units": "ph / s"},
            ),
        },
        coords={
            "detector_x_pixel": [0, 1, 2, 3, 4],
            "detector_doppler_velocity": (
                ("detector_x_pixel",),
                [-200.0, -100.0, 0.0, 100.0, 200.0],
                {"units": "km/s"},
            ),
        },
    )


def test_wavelength_doppler_round_trip() -> None:
    resp = _tiny_response()
    with_vel = synthesis_utils.wavelength_to_doppler(resp)

    assert u.Unit(with_vel.detector_doppler_velocity.attrs["units"]) == u.km / u.s
    assert "detector_doppler_velocity" not in resp.coords  # input must not be mutated

    back = synthesis_utils.doppler_to_wavelength(with_vel.drop_vars("detector_wavelength"))
    np.testing.assert_allclose(back.detector_wavelength.values, resp.detector_wavelength.values, rtol=1e-10)
    assert u.Unit(back.detector_wavelength.attrs["units"]) == u.AA


def test_doppler_to_wavelength_converts_the_coordinate_it_is_given() -> None:
    axis = ("doppler_velocity", [-300.0, 0.0, 300.0], {"units": "km / s"})
    mapped = _tiny_response().assign_coords(doppler_velocity=axis)
    with pytest.raises(ValueError, match="already has a detector_wavelength"):
        synthesis_utils.doppler_to_wavelength(mapped, doppler_name="doppler_velocity")
    resp = mapped.drop_vars("detector_wavelength")

    out = synthesis_utils.doppler_to_wavelength(resp, doppler_name="doppler_velocity")

    assert out.detector_wavelength.sizes == {"line": 2, "doppler_velocity": 3}
    np.testing.assert_allclose(out.detector_wavelength.sel(doppler_velocity=0.0), resp.line_wavelength)
    np.testing.assert_allclose(
        out.detector_wavelength.isel(line=1, doppler_velocity=2), 171.073 * (1 + 300 / 299792.458)
    )


def test_wavelength_to_doppler_normalizes_units() -> None:
    # Same physical wavelengths expressed in nm must give the same Doppler shift.
    resp = _tiny_response()
    resp_nm = resp.assign_coords(detector_wavelength=resp.detector_wavelength / 10.0)
    resp_nm.detector_wavelength.attrs["units"] = "nm"

    angstrom = synthesis_utils.wavelength_to_doppler(resp)
    nanometer = synthesis_utils.wavelength_to_doppler(resp_nm)
    np.testing.assert_allclose(
        angstrom.detector_doppler_velocity.values,
        nanometer.detector_doppler_velocity.values,
        rtol=1e-9,
        atol=1e-6,
    )
    del resp.detector_wavelength.attrs["units"]
    with pytest.raises(ValueError, match=r"data\.detector_wavelength must define units"):
        synthesis_utils.wavelength_to_doppler(resp)


def test_moments_pipeline_keeps_dask_inputs_lazy(response, raster) -> None:
    # Spectra opened with chunks="auto" (see example 06) must stay lazy through
    # wavelength_to_doppler and calculate_moments and match the eager results.
    eager_moments = synthesis_utils.calculate_moments(
        _spectrum(response.assign_attrs(history=["read_response()"]), raster)
    )
    lazy_spectrum = synthesis_utils.wavelength_to_doppler(
        vdem_synthesis(
            raster.chunk({"logT": 4}),
            response,
            sum_over=("logT", "doppler_velocity"),
        )
    )

    lazy_moments = synthesis_utils.calculate_moments(lazy_spectrum)
    assert u.Unit(eager_moments["1st"].attrs["units"]) == u.Unit(eager_moments["2nd"].attrs["units"]) == u.km / u.s
    assert u.Unit(eager_moments["0th"].attrs["units"]) == u.ph / u.s
    # the lineage of the raster and of the response, then each call
    assert [entry.split("(")[0] for entry in eager_moments.attrs["history"]] == [
        "reshape_x_to_slit_step",
        "read_response",
        "vdem_synthesis",
        "wavelength_to_doppler",
        "calculate_moments",
    ]
    for name in ("0th", "1st", "2nd"):
        assert isinstance(lazy_moments[name].data, dask_array.Array)
        # atol absorbs chunk-summation float noise where a moment is itself ~0 km/s.
        np.testing.assert_allclose(
            lazy_moments[name].compute().values, eager_moments[name].values, rtol=1e-9, atol=1e-9, equal_nan=True
        )


def test_calculate_moments_leaves_out_a_non_finite_doppler_velocity() -> None:
    # Flux without a finite velocity counts in the 0th moment only; lazy, where 0 * inf would warn.
    flux = dask_array.from_array(np.array([5.0, 3.0, 2.0]), chunks=1)
    spectrum = xr.Dataset(
        data_vars={"flux": (("detector_x_pixel",), flux, {"units": "ph / s"})},
        coords={
            "detector_x_pixel": [0, 1, 2],
            "detector_doppler_velocity": (("detector_x_pixel",), [np.nan, -100.0, np.inf], {"units": "km/s"}),
        },
    )

    moments = synthesis_utils.calculate_moments(spectrum).compute()
    assert moments["0th"].item() == 10.0
    assert moments["1st"].item() == -100.0
    assert moments["2nd"].item() == 0.0

    # 50 km/s given in m/s: the -100 km/s and infinite pixels are cut, the one without a velocity is kept.
    moments = synthesis_utils.calculate_moments(spectrum, maximum_doppler_velocity=5e4 * u.m / u.s).compute()

    assert moments["0th"].item() == 5.0
    assert np.isnan(moments["1st"].item())
    assert np.isnan(moments["2nd"].item())


def test_calculate_moments_requires_a_doppler_velocity_along_the_flux() -> None:
    spectrum = _tiny_moment_spectrum()
    with pytest.raises(ValueError, match=r"run wavelength_to_doppler first"):
        synthesis_utils.calculate_moments(spectrum.drop_vars("detector_doppler_velocity"))
    unrelated = spectrum.assign_coords(detector_doppler_velocity=("other", [0.0, 100.0], {"units": "km/s"}))
    with pytest.raises(ValueError, match=r"dimensions must be a subset"):
        synthesis_utils.calculate_moments(unrelated)


def test_calculate_moments_with_and_without_masks() -> None:
    spectrum = _tiny_moment_spectrum()
    flux, velocity = spectrum.flux.values, spectrum.detector_doppler_velocity.values

    moments = synthesis_utils.calculate_moments(spectrum)
    first = np.average(velocity, weights=flux)
    assert moments["0th"].item() == flux.sum()
    np.testing.assert_allclose(moments["1st"].item(), first)
    np.testing.assert_allclose(moments["2nd"].item(), np.sqrt(np.average((velocity - first) ** 2, weights=flux)))
    moments = synthesis_utils.calculate_moments(spectrum, peak_half_width=1 * u.pix)
    assert moments["0th"].item() == 10.0
    assert moments["1st"].item() == 0.0
    assert moments["2nd"].item() == 0.0


def _tiny_vdem_inputs():
    # x (axis 0) and y (axis 1) lengths differ so the test also pins the x-then-y axis order.
    return {
        "temperature": np.full((2, 3, 2), 1e5) * u.K,
        "velocity": np.zeros((2, 3, 2)) * u.km / u.s,
        "ne_nh": np.ones((2, 3, 2)) * u.cm**-6,
        "cell_length": np.array([2.0, 3.0]) * u.cm,
        "x": np.array([10.0, 11.0]) * u.cm,
        "y": np.array([20.0, 21.0, 22.0]) * u.cm,
        "velocity_grid": np.array([-1.0, 0.0, 1.0]) * u.km / u.s,
        "logT_grid": np.array([4.5, 5.0, 5.5]) * u.dex(u.K),
    }


def _expected_tiny_vdem():
    # Every column is isothermal at logT 5, so both cells land whole in the 5.0 bin at v = 0:
    # ne_nh 1 * (2 + 3) cm / 1e27 = 5e-27.
    expected = np.zeros((3, 3, 2, 3))
    expected[1, 1] = 5e-27
    return expected


def test_create_simple_vdem_tiny_cube() -> None:
    result = synthesis_utils.create_simple_vdem(**_tiny_vdem_inputs())

    assert result.vdem.dims == ("logT", "doppler_velocity", "x", "y")
    np.testing.assert_array_equal(result.logT.values, [4.5, 5.0, 5.5])
    np.testing.assert_array_equal(result.doppler_velocity.values, [-1.0, -0.0, 1.0])
    np.testing.assert_array_equal(result.x.values, [10.0, 11.0])
    np.testing.assert_array_equal(result.y.values, [20.0, 21.0, 22.0])
    np.testing.assert_allclose(result.vdem.values, _expected_tiny_vdem(), rtol=1e-12)
    units = {name: result[name].attrs["units"] for name in ("vdem", "logT", "doppler_velocity", "x", "y")}
    assert units == {"vdem": "1e27 / cm5", "logT": "dex(K)", "doppler_velocity": "km/s", "x": "cm", "y": "cm"}
    assert result.attrs["history"][0].startswith("create_simple_vdem(")


def test_create_simple_vdem_converts_its_inputs() -> None:
    # The same cube in other units gives the same VDEM, so no input is read as a bare number.
    inputs = _tiny_vdem_inputs()
    inputs["velocity"] = np.full((2, 3, 2), 1.0) * u.km / u.s
    expected = synthesis_utils.create_simple_vdem(**inputs)
    other_units = {
        "temperature": u.MK,
        "velocity": u.m / u.s,
        "ne_nh": u.m**-6,
        "cell_length": u.m,
        "x": u.m,
        "y": u.m,
        "velocity_grid": u.m / u.s,
        "logT_grid": u.K,  # a linear temperature grid is taken as its logarithm
    }

    result = synthesis_utils.create_simple_vdem(**{name: inputs[name].to(unit) for name, unit in other_units.items()})

    # atol=0: VDEM values are of order 1e-27, far below the default absolute tolerance.
    xr.testing.assert_allclose(result.vdem, expected.vdem, rtol=1e-12, atol=0)


def test_create_simple_vdem_non_finite_emission_stays_in_its_own_bins(caplog) -> None:
    # Every cell sits exactly on the logT 5.0 and 0 km/s centers, so it has no share of its neighbours, and
    # NaN times 0 is NaN.
    inputs = _tiny_vdem_inputs()
    ne_nh = np.ones((2, 3, 2))
    ne_nh[0, 0, 1] = np.nan
    inputs["ne_nh"] = ne_nh * u.cm**-6

    for method in ("span", "linear"):
        column = synthesis_utils.create_simple_vdem(**inputs, temperature_bin_method=method).vdem.isel(x=0, y=0)
        np.testing.assert_array_equal(column.values, [[0, 0, 0], [0, np.nan, 0], [0, 0, 0]])
    assert "ne_nh contains non-finite" in caplog.text


def test_create_simple_vdem_velocity_on_and_past_the_outer_edges(caplog) -> None:
    # Centers [-1, 0, 1] km/s have outer edges at -1.5 and 1.5. Each (x, y) column has one velocity:
    # midway between centers splits 50/50, between an end center and its edge goes wholly to the end
    # bin, and past an edge adds nothing. doppler_velocity is [-1, 0, 1], the velocities negated.
    inputs = _tiny_vdem_inputs()
    column_velocity = np.array([[-0.5, 0.5, 1.25], [-1.25, 1.6, -1.6]])
    inputs["velocity"] = np.repeat(column_velocity[:, :, np.newaxis], 2, axis=2) * u.km / u.s
    shares = np.array([[[0, 0.5, 0.5], [0.5, 0.5, 0], [1, 0, 0]], [[0, 0, 1], [0, 0, 0], [0, 0, 0]]])

    vdem = synthesis_utils.create_simple_vdem(**inputs).vdem.sum(dim="logT")
    # Each column holds 5e-27 (see _expected_tiny_vdem); the 2 of 6 past an edge are 33.3 %.
    np.testing.assert_allclose(vdem.transpose("x", "y", "doppler_velocity").values, 5e-27 * shares, rtol=1e-12, atol=0)
    assert "0 % is hotter than logT 5.75 and 33.3 % moves faster" in caplog.text


def test_create_simple_vdem_flow_towards_observer_is_blueshifted() -> None:
    # +1 km/s is towards the observer, so all emission must sit at doppler_velocity == -1. The
    # grid is asymmetric so that a missing reversal of the data or the axis also moves it.
    inputs = _tiny_vdem_inputs()
    inputs["velocity"] = np.full((2, 3, 2), 1.0) * u.km / u.s
    inputs["velocity_grid"] = np.array([-1.0, 0.0, 1.0, 2.0]) * u.km / u.s

    emission = synthesis_utils.create_simple_vdem(**inputs).vdem.sum(dim=("logT", "x", "y"))
    assert emission.sel(doppler_velocity=-1.0).item() > 0
    assert emission.sel(doppler_velocity=-1.0).item() == emission.sum().item()


@pytest.mark.parametrize(
    ("name", "grid"),
    [
        # Binned with its first spacing, this grid would put a 30 km/s flow towards the observer at -10 km/s.
        ("velocity_grid", np.array([0.0, 10.0, 40.0]) * u.km / u.s),
        ("logT_grid", np.array([4.5, 5.0, 6.0]) * u.dex(u.K)),
        ("logT_grid", np.array([5.0, 5.1, 5.2001]) * u.dex(u.K)),  # uneven by more than a few float32 rounding steps
        ("logT_grid", np.array([5.0]) * u.dex(u.K)),
    ],
)
def test_create_simple_vdem_refuses_a_grid_it_cannot_bin(name, grid) -> None:
    inputs = _tiny_vdem_inputs()
    inputs[name] = grid

    with pytest.raises(ValueError, match=name):
        synthesis_utils.create_simple_vdem(**inputs)


def test_create_simple_vdem_accepts_an_even_grid_rounded_to_float32() -> None:
    inputs = _tiny_vdem_inputs()
    inputs["velocity_grid"] = np.linspace(-1.0, 1.0, 21, dtype=np.float32) * u.km / u.s
    # In float64, each label rounded to float32 on its own, as a VDEM's logT read back from a store.
    grid = np.arange(4.6, 7.5, 0.0005).astype(np.float32).astype(float)
    inputs["logT_grid"] = grid * u.dex(u.K)
    # Repeating the rounded first spacing moves plasma near the far end by two bins.
    inputs["temperature"] = np.full((2, 3, 2), 10 ** grid[-55]) * u.K

    emission = synthesis_utils.create_simple_vdem(**inputs).vdem.sum(dim=("doppler_velocity", "x", "y"))
    assert emission.sel(logT=grid[-55]).item() > 0
    assert emission.sel(logT=grid[-55]).item() == emission.sum().item()


def test_create_simple_vdem_internal_x_slices_are_exact() -> None:
    # Multiple x indices exercise the per-slice worker tasks; each must be exact.
    inputs = _tiny_vdem_inputs()
    n_x = 3
    shape = (n_x, 3, 2)
    inputs["temperature"] = np.full(shape, 1e5) * u.K
    inputs["velocity"] = np.zeros(shape) * u.km / u.s
    x_scale = np.arange(1.0, n_x + 1)
    inputs["ne_nh"] = np.broadcast_to(x_scale[:, np.newaxis, np.newaxis], shape) * u.cm**-6
    inputs["x"] = np.arange(n_x) * u.cm

    result = synthesis_utils.create_simple_vdem(**inputs)

    expected = _expected_tiny_vdem()[:, :, :1, :] * x_scale[np.newaxis, np.newaxis, :, np.newaxis]
    np.testing.assert_allclose(result.vdem.values, expected, rtol=1e-12)


def test_create_simple_vdem_integration_axis_matches_transposed_input() -> None:
    # ne_nh varies along every axis so a mix-up cannot cancel.
    inputs = _tiny_vdem_inputs()
    inputs["ne_nh"] = np.linspace(1.0, 2.0, 12).reshape(2, 3, 2) * u.cm**-6
    default = synthesis_utils.create_simple_vdem(**inputs)

    moved = dict(inputs)
    for cube in ("temperature", "velocity", "ne_nh"):
        moved[cube] = np.moveaxis(inputs[cube], 2, 0)
    result = synthesis_utils.create_simple_vdem(**moved, integration_axis=0)
    np.testing.assert_array_equal(result.vdem.values, default.vdem.values)


@pytest.mark.parametrize(
    ("temperature", "velocity", "message"),
    [
        (10.0, 0.0, None),  # cooler than the bin edges 4.25 to 5.75, as a chromosphere: expected, so not reported
        (1e9, 0.0, "100 % is hotter than logT 5.75 and 0 % moves faster"),
    ],
)
def test_create_simple_vdem_leaves_out_plasma_outside_the_grids(temperature, velocity, message, caplog) -> None:
    inputs = _tiny_vdem_inputs()
    inputs["temperature"] = np.full((2, 3, 2), temperature) * u.K
    inputs["velocity"] = np.full((2, 3, 2), velocity) * u.km / u.s

    assert synthesis_utils.create_simple_vdem(**inputs).vdem.values.sum() == 0.0
    assert ("left out of the VDEM" in caplog.text) == (message is not None)
    if message is not None:
        assert message in caplog.text


def test_create_simple_vdem_temperature_on_bin_edge_lands_in_upper_bin() -> None:
    # log T bins are half-open: an isothermal cube exactly on the 4.5|5.0 edge (4.75) lands
    # in the 5.0 bin. Six columns of 5e-27 each give 3e-26.
    inputs = _tiny_vdem_inputs()
    inputs["temperature"] = np.full((2, 3, 2), 10**4.75) * u.K

    result = synthesis_utils.create_simple_vdem(**inputs)
    np.testing.assert_allclose(result.vdem.values.sum(axis=(1, 2, 3)), [0.0, 3e-26, 0.0], rtol=1e-12)


@pytest.mark.parametrize(
    ("log_temperature", "expected"),
    [
        # Cell 1 spans logT 4.5 -> 5.5, which the bin edges 4.75 and 5.25 cut 0.25 : 0.5 : 0.25,
        # so its 3e-27 splits 0.75e-27 : 1.5e-27 : 0.75e-27; cell 0 (2e-27) sits at 4.5.
        ([4.5, 5.5], [2.75e-27, 1.5e-27, 0.75e-27]),
        # Cell 0 at 3.75 is below the grid; 0.25 of cell 1's 0.75 dex span is above the 4.25 edge: 3e-27 / 3.
        ([3.75, 4.5], [1e-27, 0.0, 0.0]),
    ],
)
def test_create_simple_vdem_splits_a_cell_by_its_log_temperature_span(log_temperature, expected) -> None:
    inputs = _tiny_vdem_inputs()
    inputs["temperature"] = np.broadcast_to(10 ** np.array(log_temperature), (2, 3, 2)) * u.K

    result = synthesis_utils.create_simple_vdem(**inputs)
    np.testing.assert_allclose(result.vdem.values[:, 1, 0, 0], expected, rtol=1e-12)


def test_create_simple_vdem_linear_shares_a_cell_between_four_bins() -> None:
    # logT 4.6 is 0.2 of the way from the 4.5 to the 5.0 center, and 2.4 km/s towards the observer 0.48 of
    # the way from 0 to 5 km/s, so the 6 columns * 5e-27 = 3e-26 go to four bins with product weights.
    inputs = _tiny_vdem_inputs()
    inputs["temperature"] = np.full((2, 3, 2), 10**4.6) * u.K
    inputs["velocity"] = np.full((2, 3, 2), 2.4) * u.km / u.s
    inputs["velocity_grid"] = np.array([-5.0, 0.0, 5.0]) * u.km / u.s

    vdem = synthesis_utils.create_simple_vdem(**inputs, temperature_bin_method="linear").vdem.sum(dim=("x", "y"))

    # Rows are logT [4.5, 5.0, 5.5], columns doppler_velocity [-5, 0, 5], the velocities negated.
    expected = 3e-26 * np.array([[0.8 * 0.48, 0.8 * 0.52, 0], [0.2 * 0.48, 0.2 * 0.52, 0], [0, 0, 0]])
    np.testing.assert_allclose(vdem.values, expected, rtol=1e-12, atol=0)


def test_create_simple_vdem_linear_log_temperature_on_and_past_the_outer_edges(caplog) -> None:
    # Centers [4.5, 5.0, 5.5] have outer edges at 4.25 and 5.75. Each (x, y) column has one log T:
    # between an end center and its edge goes wholly to the end bin, and past an edge adds nothing.
    inputs = _tiny_vdem_inputs()
    column_log_temperature = np.array([[4.3, 5.7, 4.75], [4.2, 5.8, 5.25]])
    inputs["temperature"] = np.repeat(10 ** column_log_temperature[:, :, np.newaxis], 2, axis=2) * u.K
    shares = np.array([[[1, 0, 0], [0, 0, 1], [0.5, 0.5, 0]], [[0, 0, 0], [0, 0, 0], [0, 0.5, 0.5]]])

    vdem = synthesis_utils.create_simple_vdem(**inputs, temperature_bin_method="linear").vdem.sum(
        dim="doppler_velocity"
    )

    np.testing.assert_allclose(vdem.transpose("x", "y", "logT").values, 5e-27 * shares, rtol=1e-12, atol=0)
    # 1 of the 5 columns from the 4.25 edge up is hotter than the grid; the one at 4.2 is cooler, so not counted.
    assert [record.levelname for record in caplog.records if "left out" in record.getMessage()] == ["WARNING"]
    assert "20 % is hotter than logT 5.75 and 0 % moves faster" in caplog.text


def test_create_simple_vdem_refuses_an_unknown_temperature_bin_method() -> None:
    with pytest.raises(ValueError, match=r"temperature_bin_method must be one of \('span', 'linear'\), got 'nearest'"):
        synthesis_utils.create_simple_vdem(**_tiny_vdem_inputs(), temperature_bin_method="nearest")


def test_create_simple_vdem_conserves_emission_at_any_resolution(caplog) -> None:
    # A logT 4.3 -> 5.7 ramp over 10 cm with ne_nh 1 in 9 cells: each column holds 10 / 1e27.
    inputs = _tiny_vdem_inputs()
    shape = (2, 3, 9)
    inputs["temperature"] = np.broadcast_to(np.logspace(4.3, 5.7, 9), shape) * u.K
    inputs["velocity"] = np.zeros(shape) * u.km / u.s
    inputs["ne_nh"] = np.ones(shape) * u.cm**-6
    inputs["cell_length"] = np.full(9, 10.0 / 9) * u.cm

    result = synthesis_utils.create_simple_vdem(**inputs)
    np.testing.assert_allclose(result.vdem.values.sum(axis=(0, 1)), np.full((2, 3), 1e-26), rtol=1e-12)
    assert "left out of the VDEM" not in caplog.text


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("temperature", np.ones((1, 2)) * u.K, "3D array"),
        ("velocity", np.zeros((1, 1, 3)) * u.km / u.s, "must match temperature"),
        ("cell_length", np.array([1.0, 2.0, 3.0]) * u.cm, "line-of-sight"),
        ("x", np.array([1.0]) * u.cm, "non-LOS"),
    ],
)
def test_create_simple_vdem_validates_inputs(key, value, match) -> None:
    inputs = _tiny_vdem_inputs()
    inputs[key] = value

    with pytest.raises(ValueError, match=match):
        synthesis_utils.create_simple_vdem(**inputs)


def _rate_spectrum(units="ph / s"):
    flux = xr.DataArray(np.array([[1.0, 2.0], [3.0, 4.0]]), dims=("line", "detector_x_pixel"), attrs={"units": units})
    return xr.Dataset({"flux": flux}, attrs={"history": ["vdem_synthesis()"]})


def test_apply_exposure_time_turns_a_rate_into_counts() -> None:
    # Half a minute of a rate per millisecond: the time is converted to the unit of the rate, and
    # recorded in seconds whatever unit it is given in.
    spectrum = _rate_spectrum("DN / ms")

    out = synthesis_utils.apply_exposure_time(spectrum, 0.5 * u.min)

    rate = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_allclose(out.flux.values, 30000 * rate)
    assert u.Unit(out.flux.attrs["units"]) == u.DN
    assert float(out.exposure_time) == 30.0
    assert out.exposure_time.attrs["units"] == "s"
    assert out.attrs["history"][-1].startswith("apply_exposure_time(")
    np.testing.assert_array_equal(spectrum.flux.values, rate)
    assert spectrum.flux.attrs["units"] == "DN / ms"
    assert "exposure_time" not in spectrum.coords
    assert spectrum.attrs["history"] == ["vdem_synthesis()"]


def test_apply_exposure_time_keeps_a_float32_flux_float32() -> None:
    spectrum = _rate_spectrum().astype(np.float32)

    out = synthesis_utils.apply_exposure_time(spectrum, 0.6 * u.s)

    assert out.flux.dtype == np.float32
    np.testing.assert_array_equal(out.flux.values, spectrum.flux.values * np.float32(0.6))


def test_remove_exposure_time_undoes_apply_exposure_time() -> None:
    spectrum = _rate_spectrum()

    back = synthesis_utils.remove_exposure_time(synthesis_utils.apply_exposure_time(spectrum, 300 * u.ms))

    np.testing.assert_allclose(back.flux.values, spectrum.flux.values)
    assert u.Unit(back.flux.attrs["units"]) == u.ph / u.s
    assert "exposure_time" not in back.coords


@pytest.mark.parametrize(
    ("spectrum", "exposure_time", "match"),
    [
        (_rate_spectrum("ph"), 1 * u.s, "not a rate"),
        (
            _rate_spectrum().assign_coords(exposure_time=((), 2.0, {"units": "s"})),
            1 * u.s,
            "already has an exposure time",
        ),
        (_rate_spectrum(), [1, 2] * u.s, "must be a scalar"),
        (_rate_spectrum(), 0 * u.s, "must be finite and positive"),
    ],
)
def test_apply_exposure_time_rejects_what_it_cannot_integrate(spectrum, exposure_time, match) -> None:
    with pytest.raises(ValueError, match=match):
        synthesis_utils.apply_exposure_time(spectrum, exposure_time)


def test_remove_exposure_time_requires_a_recorded_time() -> None:
    with pytest.raises(ValueError, match="no exposure_time coordinate"):
        synthesis_utils.remove_exposure_time(_rate_spectrum("ph"))


def test_sum_lines_per_channel_adds_the_lines_of_each_channel(response) -> None:
    # Without its first line, the first and the last line of a channel differ in wavelength.
    response = response.isel(line=slice(1, None))
    response = response.assign_coords(position=("line", np.arange(response.sizes["line"])))

    out = synthesis_utils.sum_lines_per_channel(response)

    channels = list(dict.fromkeys(response.channel.values.tolist()))
    assert out.channel.values.tolist() == channels
    assert out.detector_response.dims == tuple(
        "channel" if dim == "line" else dim for dim in response.detector_response.dims
    )
    assert out.detector_response.attrs["units"] == response.detector_response.attrs["units"]
    for channel in channels:
        lines = np.flatnonzero(response.channel.values == channel)
        expected = response.detector_response.isel(line=lines).sum("line")
        np.testing.assert_allclose(out.detector_response.sel(channel=channel).values, expected.values)
        # The first line of the channel gives its coordinates.
        assert int(out.position.sel(channel=channel)) == lines[0]
    # A wavelength only where every line of the channel has the same one.
    np.testing.assert_equal(out.line_wavelength.values, [np.nan, 171.073, 284.163])
    assert out.line_wavelength.attrs["units"] == response.line_wavelength.attrs["units"]
    assert out.attrs["history"][-1].startswith("sum_lines_per_channel(")


def test_sum_lines_per_channel_takes_a_channel_coordinate_read_lazily(response) -> None:
    lazy = response.assign_coords(channel=("line", dask_array.from_array(response.channel.values)))

    xr.testing.assert_equal(
        synthesis_utils.sum_lines_per_channel(lazy), synthesis_utils.sum_lines_per_channel(response)
    )


def test_sum_lines_per_channel_takes_a_line_dimension_without_a_coordinate(response) -> None:
    xr.testing.assert_identical(
        synthesis_utils.sum_lines_per_channel(response.drop_vars("line")),
        synthesis_utils.sum_lines_per_channel(response),
    )


def test_sum_lines_per_channel_keeps_the_order_in_which_channels_first_appear(response) -> None:
    reversed_lines = response.isel(line=slice(None, None, -1))

    out = synthesis_utils.sum_lines_per_channel(reversed_lines)

    assert out.channel.values.tolist() == list(dict.fromkeys(reversed_lines.channel.values.tolist()))
    xr.testing.assert_allclose(
        out.detector_response.sortby("channel"),
        synthesis_utils.sum_lines_per_channel(response).detector_response.sortby("channel"),
    )


def test_sum_lines_per_channel_sums_the_slits_on_request(response, raster) -> None:
    # Keep slit in the spectrum, so that the sum over slits is this function's.
    spectrum = vdem_synthesis(raster, response, sum_over=("logT", "doppler_velocity"))

    out = synthesis_utils.sum_lines_per_channel(spectrum, sum_slits=True)

    assert "slit" not in out.dims
    assert "detector_wavelength" not in out.coords  # it is per slit, so it goes with the slits
    expected = synthesis_utils.sum_lines_per_channel(spectrum).flux.sum("slit")
    xr.testing.assert_allclose(out.flux, expected)
    assert u.Unit(out.flux.attrs["units"]) == u.Unit(spectrum.flux.attrs["units"])
    # Data without slits has nothing more to sum.
    one_slit = spectrum.isel(slit=0, drop=True)
    xr.testing.assert_allclose(
        synthesis_utils.sum_lines_per_channel(one_slit, sum_slits=True).flux,
        synthesis_utils.sum_lines_per_channel(spectrum).flux.isel(slit=0, drop=True),
    )


def test_sum_lines_per_channel_keeps_the_variables_in_their_order(response) -> None:
    # A variable without lines stays as it is, and each sum takes the place of the variable it replaces.
    data = response.assign(exposure=("logT", np.ones(response.sizes["logT"])), twice=response.detector_response * 2)

    out = synthesis_utils.sum_lines_per_channel(data)

    assert list(out.data_vars) == ["detector_response", "exposure", "twice"]
    xr.testing.assert_identical(out.exposure.variable, data.exposure.variable)
    np.testing.assert_array_equal(out.twice, 2 * out.detector_response)  # summed per channel too, not left per line


def test_sum_lines_per_channel_keeps_a_nan_in_the_sum(response) -> None:
    holed = response.copy(deep=True)
    holed.detector_response[{"line": 0, "logT": 0}] = np.nan

    out = synthesis_utils.sum_lines_per_channel(holed)

    first_channel = out.detector_response.isel(channel=0)
    assert bool(np.isnan(first_channel.isel(logT=0)).all())
    assert bool(np.isfinite(first_channel.isel(logT=1)).all())


def test_sum_lines_per_channel_requires_a_channel_along_line(response) -> None:
    with pytest.raises(ValueError, match="channel coordinate along it"):
        synthesis_utils.sum_lines_per_channel(response.drop_vars("channel"))
    with pytest.raises(ValueError, match="channel coordinate along it"):
        synthesis_utils.sum_lines_per_channel(response.drop_vars("channel").assign_coords(channel=171))
