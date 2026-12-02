import io
import shutil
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


def _archive(cache, *members, release="v1"):
    """
    A tarball holding ``members`` of ``release`` in the folder ``flare``, cached as
    pooch caches it.
    """
    with tarfile.open(cache / "flare.tar.gz", "w:gz") as tar:
        for member in members:
            data = f"{member} {release}".encode()
            info = tarfile.TarInfo(f"flare/{member}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return str(cache / "flare.tar.gz")


# pooch downloads an archive again when it changed (update) or when its tarball was deleted (download).
@pytest.mark.parametrize("action", ["update", "download"])
def test_an_archive_downloaded_again_replaces_its_folder(tmp_path, monkeypatch, action):
    process = muse.data._untar_anew("flare", "sha256:v1")
    process(_archive(tmp_path, "old.txt", "kept.txt"), "download", None)
    folder = tmp_path / "flare" / "flare"
    in_place = []
    rmtree = shutil.rmtree

    def kill_point(path, *args, **kwargs):
        # What a kill during this deletion would leave in place.
        in_place.append(sorted(member.name for member in folder.iterdir()))
        rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", kill_point)
    process(_archive(tmp_path, "kept.txt"), action, None)

    assert sorted(path.name for path in folder.iterdir()) == ["kept.txt"]
    # The old folder is deleted only once the new one is in place.
    assert in_place == [["kept.txt"]]


def test_a_fetch_keeps_a_whole_folder_and_extracts_one_that_lost_members(tmp_path):
    process = muse.data._untar_anew("flare", "sha256:v1")
    fname = _archive(tmp_path, "a.txt", "b.txt")
    process(fname, "download", None)
    folder = tmp_path / "flare"
    inode = folder.stat().st_ino
    process(fname, "fetch", None)
    assert folder.stat().st_ino == inode

    (folder / "flare" / "b.txt").unlink()
    process(fname, "fetch", None)
    assert sorted(path.name for path in (folder / "flare").iterdir()) == ["a.txt", "b.txt"]


def test_a_fetch_after_a_killed_update_extracts_the_new_archive(tmp_path):
    muse.data._untar_anew("flare", "sha256:v1")(_archive(tmp_path, "a.txt"), "download", None)
    # What a kill mid-update leaves: the new archive, of the same members, beside the old folder.
    fname = _archive(tmp_path, "a.txt", release="v2")
    muse.data._untar_anew("flare", "sha256:v2")(fname, "fetch", None)
    assert (tmp_path / "flare" / "flare" / "a.txt").read_text() == "a.txt v2"


def test_a_failed_extraction_keeps_the_old_folder_and_the_archive(tmp_path, monkeypatch):
    process = muse.data._untar_anew("flare", "sha256:v1")
    process(_archive(tmp_path, "old.txt"), "download", None)
    extractall = tarfile.TarFile.extractall

    def disk_full(*args, **kwargs):
        extractall(*args, **kwargs)
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(tarfile.TarFile, "extractall", disk_full)
    with pytest.raises(OSError, match="disk full"):
        process(_archive(tmp_path, "new.txt"), "update", None)

    assert [path.name for path in (tmp_path / "flare" / "flare").iterdir()] == ["old.txt"]
    # No staging folder is left, and the verified archive stays for the retry.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["flare", "flare.tar.gz"]
