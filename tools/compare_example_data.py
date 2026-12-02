"""
Compare the example data a gallery build wrote with the copies muse downloads.

Usage: ``python tools/compare_example_data.py <folder>``, where the folder is the
``MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR`` of a serial gallery build. A variable differs
when its numeric dtype, dims, shape or attributes do. A float32 variable differs when
its total moves by more than ``TOTAL_RTOL`` of the sum of its magnitudes, or more than
``BIN_SHARE`` of its non-zero bins by more than ``BIN_RTOL``; a float64 one when any
value moves by more than ``STRICT_RTOL`` of its largest.
"""

import os
import sys
import tempfile
import itertools
from pathlib import Path

import numpy as np

from muse.data import _ZARR_HASHES, fetch_example_data
from muse.utils.utils import _open_dataset_file

# Written anew by every build, or by the environment; a change that matters shows in the values.
IGNORED_ATTRS = {"history", "date_created", "date_modified", "muse_version", "chiantipy_version"}
# Rounding between machines moves a float32 total in the 7th digit and its bins by a few float32 steps,
# but a cell on a bin edge can land in the next bin, so single bins may differ by any amount.
TOTAL_RTOL = 1e-5
BIN_RTOL = 1e-2
BIN_SHARE = 1e-3
# float64 values (line lists, coordinates) agree between machines to 1e-15.
STRICT_RTOL = 1e-5
# Tutorial 09 reads this published line list. The gallery builds the other registered ZIPs.
INPUT_ONLY = {"muse_chianti_line_list_171_FeIX171.073_sun_coronal_2021_chianti_density.zarr.zip"}


def blocks(a) -> list[dict]:
    """
    Indexers that cover ``a`` a stored chunk at a time.
    """
    chunks = a.encoding.get("chunks") or a.shape
    per_axis = [
        [slice(start, start + max(step, 1)) for start in range(0, size, max(step, 1))] or [slice(None)]
        for size, step in zip(a.shape, chunks, strict=True)
    ]
    return [dict(zip(a.dims, index, strict=True)) for index in itertools.product(*per_axis)]


def value_differences(name: str, a, b) -> list[str]:
    """
    How two floating-point variables of the same dtype differ beyond the rounding
    between machines.
    """
    moved = scale = largest = worst = 0.0
    nonzero = beyond = 0
    # A stored chunk at a time: the synthetic spectra (2.5 GB), their copy and the temporaries would not fit 16 GB.
    for index in blocks(a):
        x, y = a.isel(index).values, b.isel(index).values
        # NaN and infinity must match exactly; the limits below hold for finite values only.
        finite = np.isfinite(x)
        if not np.array_equal(finite, np.isfinite(y)) or not np.array_equal(x[~finite], y[~finite], equal_nan=True):
            return [f"{name}: NaN or infinity in other places"]
        x, y = np.where(finite, x, 0), np.where(finite, y, 0)
        moved += np.sum(x, dtype=np.float64) - np.sum(y, dtype=np.float64)
        scale += np.sum(np.abs(y), dtype=np.float64)
        larger = np.maximum(np.abs(x), np.abs(y))
        nonzero += np.count_nonzero(larger > 0)
        beyond += np.count_nonzero(np.abs(x - y) > BIN_RTOL * larger)
        largest = max(largest, float(np.max(np.abs(y), initial=0.0)))
        worst = max(worst, float(np.max(np.abs(x - y), initial=0.0)))
    if a.dtype.itemsize > 4:
        if worst > STRICT_RTOL * largest:
            return [f"{name}: differs by {worst / largest:.1e} of its largest value" if largest else f"{name}: zero in the upload, not in the build"]
        return []
    problems = []
    if abs(moved) > TOTAL_RTOL * scale:
        problems.append(f"{name}: total moved by {abs(moved) / (scale or 1):.1e} of the sum of its magnitudes")
    if nonzero and beyond / nonzero > BIN_SHARE:
        problems.append(f"{name}: {beyond / nonzero:.2%} of its non-zero bins differ by more than {BIN_RTOL:.0%}")
    return problems


def differing_attrs(built: dict, uploaded: dict, ignored: set[str] = frozenset()) -> list[str]:
    """
    The attributes that differ, arrays compared element by element.
    """
    keys = (set(built) | set(uploaded)) - ignored
    return sorted(key for key in keys if key not in built or key not in uploaded or not np.array_equal(built[key], uploaded[key]))


def text(values: np.ndarray) -> np.ndarray:
    """
    Text as str, whether stored as bytes or str.
    """
    return values.astype(str) if values.dtype.kind == "S" else values


def differences(built, uploaded) -> list[str]:
    """
    What differs between two datasets beyond the rounding between machines.
    """
    only = set(built.variables) ^ set(uploaded.variables)
    problems = [f"variables {sorted(only)} in one only"] if only else []
    for name in sorted(set(built.variables) & set(uploaded.variables)):
        a, b = built[name], uploaded[name]
        # A numeric dtype must match; text may be stored as bytes or str, fixed-width or variable-length.
        numeric = a.dtype.kind in "biufcmM" or b.dtype.kind in "biufcmM"
        if (numeric and a.dtype != b.dtype) or a.dims != b.dims or a.shape != b.shape:
            problems.append(f"{name}: {a.dtype} {a.dims} {a.shape} against {b.dtype} {b.dims} {b.shape}")
        elif a.dtype.kind == "f" and b.dtype.kind == "f":
            problems += value_differences(name, a, b)
        elif not np.array_equal(text(a.values), text(b.values)):
            problems.append(f"{name}: values differ")
        if differing_attrs(a.attrs, b.attrs):
            problems.append(f"{name}: attributes differ")
    problems += [f"attribute {key} differs" for key in differing_attrs(built.attrs, uploaded.attrs, IGNORED_ATTRS)]
    return problems


def main(folder: str) -> int:
    built = {path.name: path for path in Path(folder).glob("*.zarr.zip")}
    failed = False
    # An empty output folder, so fetch_example_data downloads the uploaded copy.
    with tempfile.TemporaryDirectory() as empty:
        os.environ["MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR"] = empty
        for name in sorted(_ZARR_HASHES.keys() - INPUT_ONLY):
            if name not in built:
                print(f"{name}: not built")
                failed = True
                continue
            with _open_dataset_file(built[name]) as local, _open_dataset_file(fetch_example_data(name)) as uploaded:
                problems = differences(local, uploaded)
            print(f"{name}: " + ("; ".join(problems) if problems else "the same"))
            failed |= bool(problems)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
