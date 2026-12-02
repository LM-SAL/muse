import tarfile
import zipfile

import pytest
import xarray as xr

import muse.data
from muse.data import _data_release, fetch_example_data, open_example_dataset, save_example_dataset


def test_unknown_name_raises():
    with pytest.raises(ValueError, match="not a known example data file"):
        fetch_example_data("nope.nc")


def test_local_tutorial_output_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR", str(tmp_path))
    local_path = tmp_path / "muse_synthetic_spectra.zarr.zip"
    local_path.touch()

    assert fetch_example_data("muse_synthetic_spectra.zarr.zip") == local_path


@pytest.mark.parametrize(("version", "release"), [("0.4.2.dev12+g1a2b3c4", "main"), ("0.4.1", "v0.4.0")])
def test_a_development_version_reads_main_and_a_release_the_frozen_data(version, release):
    assert _data_release(version, "v0.4.0") == release


def test_a_release_that_names_no_data_release_is_refused():
    with pytest.raises(ValueError, match="names no muse-data release"):
        _data_release("0.4.0", None)


def test_gallery_zip_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR", str(tmp_path))
    name = "muse_synthetic_spectra.zarr.zip"
    original = xr.Dataset({"flux": ("line", [1.5, 2.5], {"units": "ph / s"})}, coords={"line": ["Fe IX", "Fe XV"]})
    updated = original.assign_attrs(history="second run").chunk({"line": 1})
    save_example_dataset(original, name)
    path = save_example_dataset(updated, name)

    assert path == tmp_path / name
    with zipfile.ZipFile(path) as archive:
        assert "zarr.json" in archive.namelist()
        assert len(archive.namelist()) == len(set(archive.namelist()))
    loaded = open_example_dataset(name)
    assert loaded.flux.chunks is None
    xr.testing.assert_identical(loaded, updated)
    with open_example_dataset(name, chunked=True) as reopened:
        assert reopened.flux.chunks == ((1, 1),)
        xr.testing.assert_identical(reopened.compute(), updated)


def test_a_release_that_names_no_data_release_imports_but_downloads_nothing(monkeypatch):
    monkeypatch.setattr(muse.data, "__version__", "0.4.0")
    monkeypatch.setattr(muse.data, "_DATA_RELEASE", None)

    with pytest.raises(ValueError, match="names no muse-data release"):
        fetch_example_data("flare_nature_astro")


def test_an_archive_downloaded_again_replaces_its_folder(tmp_path):
    pooch = pytest.importorskip("pooch")

    def archive(*members):
        for member in members:
            (tmp_path / member).write_text(member)
        with tarfile.open(tmp_path / "flare.tar.gz", "w:gz") as tar:
            for member in members:
                tar.add(tmp_path / member, arcname=f"flare/{member}")
        return str(tmp_path / "flare.tar.gz")

    process = muse.data._untar_anew(pooch, "flare")
    process(archive("old.txt", "kept.txt"), "download", None)
    process(archive("kept.txt"), "update", None)

    assert sorted(path.name for path in (tmp_path / "flare" / "flare").iterdir()) == ["kept.txt"]
