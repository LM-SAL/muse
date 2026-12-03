"""
Read and write the example data used by the documentation gallery.
"""

import os
import uuid
import tarfile
import contextlib
from pathlib import Path
from collections.abc import Callable

import xarray as xr

from muse import __version__
from muse.log import logger
from muse.utils.utils import _open_dataset_file, _remove, _to_zarr, _write_atomically

__all__ = ["fetch_example_data", "open_example_dataset", "save_example_dataset"]


# The frozen muse-data release a release of muse reads: that of the last release whose data changed.
# Set it at a release whose data differ, after `./upload_data.sh --release <version>` in muse-data.
_DATA_RELEASE = None


def _data_release(version: str, frozen: str | None) -> str:
    """
    The muse-data release holding the example data of ``version`` of muse.
    """
    if ".dev" in version:
        return "main"
    if frozen is None:
        msg = f"muse {version} names no muse-data release: set _DATA_RELEASE in muse/data/__init__.py"
        raise ValueError(msg)
    return frozen


# Its release is filled in at download, so muse.data imports whatever the version.
_EXAMPLE_DATA_URL = "https://github.com/LM-SAL/muse-data/releases/download/{release}/"

#: File name -> (download URL, SHA-256 hash, cache subdirectory).
_REGISTRY = {
    "flare_nature_astro": (
        f"{_EXAMPLE_DATA_URL}flare_nature_astro.tar.gz",
        "sha256:f14aaf1608033ff6c5ac39f053f1c5f0a48ba7cb9c522350d146ff9561d3b349",
        "flare_nature_astro",
    ),
    # Hinode/EIS's effective area from SolarSoft (hesperia.gsfc.nasa.gov/ssw/hinode/eis/response), whose server resets downloads.
    "EIS_EffArea_B.005": (
        f"{_EXAMPLE_DATA_URL}EIS_EffArea_B.005",
        "sha256:b56e5c2873b10bdc9bd31d0f342e5ecc0491ff752ece5807f1d8de2f94d15d64",
        "eis_calibration",
    ),
}


# Published ZIPs share a download location and cache directory.
_ZARR_HASHES = {
    "aia_chianti_line_list_94_Fe_sun_coronal_2021_chianti.zarr.zip": "6e9164f83e79dca1a6feb12e15dcce9555edd5f8bec58aa9ce47ab8abe08083f",
    "eis_chianti_line_list_174_175_FeX_sun_coronal_2021_chianti_density.zarr.zip": "85d004683e980289e1fe06946085bdb37195d04150a87dbe9afd5d63793ae8ba",
    "eis_chianti_line_list_195_FeXII_sun_coronal_2021_chianti.zarr.zip": "d7b410d97d0169ceae9ddceef9c826d612366bcc7566933cbf0255dca575bc35",
    "muse_chianti_line_list_108_FeXIX108.355_FeXXI108.117_sun_coronal_2021_chianti.zarr.zip": "7ea8b5c6e4405259c7713917c6f5e0562c7328872dbab76f7c78a64e9050afc4",
    "muse_chianti_line_list_171_FeIX171.073_sun_coronal_2021_chianti.zarr.zip": "956e468f43f2880f68ee3fd5f9b391b2e9d479ef65f0b07c92b9abbe42c92c74",
    "muse_chianti_line_list_171_FeIX171.073_sun_coronal_2021_chianti_density.zarr.zip": "9ea6ea97aad8ad53d373d900f201df37686613d0769c7640e7b30d41be427ba4",
    "muse_chianti_line_list_284_FeXV284.163_sun_coronal_2021_chianti.zarr.zip": "82e9d9e4d5cec21b10b490d5e341651339a1510324b261dd5c18220413818d43",
    "muse_example_vdem.zarr.zip": "4a1dcd248c63b6f225599725a0a84a45bda1fa3de9348acc895985bdd8644eee",
    "muse_example_vdem_density.zarr.zip": "51db6858c9389169283200c9664b52b5905ef35dea0dddade6fecab8921980ef",
    "muse_sg_response_108_FeXIX108.355_FeXXI108.117_sun_coronal_2021_chianti_effarea.zarr.zip": "dc054e46e2fbab3aad518002a3f082f9d1985f4c2fff88ac2658c6075992b2d4",
    "muse_sg_response_171_FeIX171.073_sun_coronal_2021_chianti_effarea.zarr.zip": "3bfb7995d259141836b8f0ea99b35fd3d70214345980e28bf7d8af77cd3f5f61",
    "muse_sg_response_284_FeXV284.163_sun_coronal_2021_chianti_effarea.zarr.zip": "7da9457624d98d8fca7fb7db9d6194fe1cad8d08aedbb10f2b822f53ff1bf4e2",
    "muse_synthetic_spectra.zarr.zip": "8ff786df252fe753b84c8c42b3968590367330fae5f830d7f6d4eb471fe23cd1",
}
_REGISTRY.update(
    {name: (f"{_EXAMPLE_DATA_URL}{name}", f"sha256:{checksum}", "gallery") for name, checksum in _ZARR_HASHES.items()}
)


def _tutorial_directory() -> Path:
    return Path(os.environ.get("MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR", "examples/synthesis_tutorial/artifacts"))


def _untar_anew(subdirectory: str, known_hash: str) -> Callable:
    """
    A pooch processor that extracts the archive of ``known_hash`` into ``subdirectory``,
    through a staging folder that replaces the folder only once the archive is extracted
    in full.
    """

    def process(fname, action, _pooch):
        destination = Path(fname).parent / subdirectory
        stamp = destination / ".archive_hash"
        # shortcut: a hard kill leaves a hidden folder, and racing extractions can fail a fetch; a file lock fixes both.
        if action == "fetch" and stamp.is_file() and stamp.read_text() == known_hash:
            with tarfile.open(fname) as tar:
                # pooch's own check, so a folder that lost members is extracted again.
                if all((destination / name).exists() for name in tar.getnames()):
                    return
        old = destination.with_name(f".{uuid.uuid4().hex}")

        def extract(staging):
            logger.info(f"Extracting {fname} to {destination}")
            staging.mkdir()
            with tarfile.open(fname) as tar:
                tar.extractall(staging, filter="data")
            # Else a fetch after a kill mid-update would keep the old folder beside the new archive.
            (staging / stamp.name).write_text(known_hash)
            # Moved aside only now, in one rename, so a kill leaves the old folder or none, never part of one.
            with contextlib.suppress(FileNotFoundError):
                destination.rename(old)

        try:
            _write_atomically(destination, extract, overwrite=True)
        finally:
            _remove(old)

    return process


def fetch_example_data(name: str) -> Path:
    """
    Download and cache an example data file of the documentation gallery.

    Gallery datasets written to
    ``MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR`` (by default
    ``examples/synthesis_tutorial/artifacts``) are used without downloading.

    Parameters
    ----------
    name : `str`
        File name, e.g. ``"muse_example_vdem.zarr.zip"``.

    Returns
    -------
    `pathlib.Path`
        Path to the local copy.
    """
    if Path(name).name == name and name.endswith(".zarr.zip"):
        local_path = _tutorial_directory() / name
        if local_path.exists():
            logger.info(f"Using the local copy of {name}: {local_path.resolve()}")
            return local_path
    if name not in _REGISTRY:
        msg = f"{name!r} is not a known example data file, expected one of: {sorted(_REGISTRY)}"
        raise ValueError(msg)
    url, known_hash, subdirectory = _REGISTRY[name]
    url = url.format(release=_data_release(__version__, _DATA_RELEASE))
    try:
        import pooch  # noqa: PLC0415
    except ImportError:
        msg = "pooch is required to download the example data, install it with `pip install pooch`"
        raise ImportError(msg) from None
    cache = Path(pooch.os_cache("muse"))
    if url.endswith(".tar.gz"):
        # Directories, such as zarr stores, are published as tarballs; retrieve extracts once.
        pooch.retrieve(
            url,
            known_hash=known_hash,
            fname=f"{name}.tar.gz",
            path=cache,
            processor=_untar_anew(subdirectory, known_hash),
        )
        return cache / subdirectory / name
    return Path(pooch.retrieve(url, known_hash=known_hash, fname=name, path=cache / subdirectory))


def open_example_dataset(name: str, *, chunked: bool = False) -> xr.Dataset:
    """
    Open a locally generated or published gallery dataset.

    Parameters
    ----------
    name : str
        Dataset filename passed to `fetch_example_data`.
    chunked : bool, optional
        Read on demand with Dask using the stored chunks. By default, load the
        dataset into memory and close the file.

    Returns
    -------
    xarray.Dataset
        The example dataset. Call its `~xarray.Dataset.close` method when
        finished with a chunked dataset.
    """
    dataset = _open_dataset_file(fetch_example_data(name), chunked=chunked)
    if chunked:
        return dataset
    with dataset:
        return dataset.load()


def save_example_dataset(
    dataset: xr.Dataset, name: str, *, writer: Callable[[xr.Dataset, Path], None] = _to_zarr
) -> Path:
    """
    Write a zipped Zarr dataset in the gallery output directory.

    Parameters
    ----------
    dataset : xarray.Dataset
        Dataset to save.
    name : str
        Filename ending in ``.zarr.zip``. A successful write replaces any
        previous copy in ``MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR`` (by default
        ``examples/synthesis_tutorial/artifacts``).
    writer : callable, optional
        Function accepting a dataset and a new ZIP path. For detector responses,
        pass `muse.instrument.save_response` to use its compression and chunk sizes.

    Returns
    -------
    pathlib.Path
        Path to the completed archive.
    """
    if Path(name).name != name or not name.endswith(".zarr.zip"):
        msg = f"Expected a filename ending in .zarr.zip, got {name!r}"
        raise ValueError(msg)
    destination = _tutorial_directory() / name
    _write_atomically(destination, lambda staging: writer(dataset, staging), overwrite=True)
    return destination
