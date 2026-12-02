"""
Read and write the example data used by the documentation gallery.
"""

import os
from pathlib import Path
from collections.abc import Callable

import xarray as xr

from muse import __version__
from muse.log import logger
from muse.utils.utils import _open_dataset_file, _replace_atomically, _to_zarr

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
    "aia_chianti_line_list_94_Fe_sun_coronal_2021_chianti.zarr.zip": "eff690a1fa0594bd77cd26ce158e626b564e16c043d7c634bc372cb4aba73ae9",
    "eis_chianti_line_list_174_175_FeX_sun_coronal_2021_chianti_density.zarr.zip": "5d35a205b9d1ab93412dd16a50c77f768b3c7d8a54a0ea81d2f0685f407c9e01",
    "eis_chianti_line_list_195_FeXII_sun_coronal_2021_chianti.zarr.zip": "1b89be1e10be23a060bbf7a6a6bf55440c177ccee297322838175978657c066f",
    "muse_chianti_line_list_108_FeXIX108.355_FeXXI108.117_sun_coronal_2021_chianti.zarr.zip": "6f5b1ad8616f98b7fd02e183ac9bad81ce58c878f3a38284e7f952086dd4e849",
    "muse_chianti_line_list_171_FeIX171.073_sun_coronal_2021_chianti.zarr.zip": "e34df852c7bdb7700d565a2340914273ba5569d43dc79d3cb2247ed561fdab20",
    "muse_chianti_line_list_171_FeIX171.073_sun_coronal_2021_chianti_density.zarr.zip": "9ea6ea97aad8ad53d373d900f201df37686613d0769c7640e7b30d41be427ba4",
    "muse_chianti_line_list_284_FeXV284.163_sun_coronal_2021_chianti.zarr.zip": "26bcc375783fb2d6c05d2e8b643a3b0e193204a114826d9747b173fc540cf3e3",
    "muse_example_vdem.zarr.zip": "51415c111b7c4a56580669d1fd103c3edd53083fb51f895b7fa67c00e4e3d795",
    "muse_example_vdem_density.zarr.zip": "7929bdfb12cbb80c29ed9da6ce6b80f6ec0a4a1e3b43f5dbd4e1b99c76bccfca",
    "muse_sg_response_108_FeXIX108.355_FeXXI108.117_sun_coronal_2021_chianti_effarea.zarr.zip": "b1c7fdc8785132635780151094419c6fc0dd0dcfc5a67fae7c0ddcdae7a29f7d",
    "muse_sg_response_171_FeIX171.073_sun_coronal_2021_chianti_effarea.zarr.zip": "e0af11c6d87753413e75e89951b2408d4525d540152ab616f29e15c85fdecdd8",
    "muse_sg_response_284_FeXV284.163_sun_coronal_2021_chianti_effarea.zarr.zip": "63c3dde63f3fbe8de4a7de62a5980908e3612450c8c3cbfe0e2cd9b3749b19c2",
    "muse_synthetic_spectra.zarr.zip": "4ed99a1ba9a0bafaca1882709b2baf73ccd4cd98f365b1ef1ed55c9922a1107b",
}
_REGISTRY.update(
    {name: (f"{_EXAMPLE_DATA_URL}{name}", f"sha256:{checksum}", "gallery") for name, checksum in _ZARR_HASHES.items()}
)


def _tutorial_directory() -> Path:
    return Path(os.environ.get("MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR", "examples/synthesis_tutorial/artifacts"))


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
    try:
        import pooch  # noqa: PLC0415
    except ImportError:
        msg = "pooch is required to download the example data, install it with `pip install pooch`"
        raise ImportError(msg) from None
    url, known_hash, subdirectory = _REGISTRY[name]
    url = url.format(release=_data_release(__version__, _DATA_RELEASE))
    cache = Path(pooch.os_cache("muse"))
    if url.endswith(".tar.gz"):
        # Directories, such as zarr stores, are published as tarballs; retrieve extracts once.
        pooch.retrieve(
            url,
            known_hash=known_hash,
            fname=f"{name}.tar.gz",
            path=cache,
            processor=pooch.Untar(extract_dir=subdirectory),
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
    _replace_atomically(destination, lambda staging: writer(dataset, staging))
    return destination
