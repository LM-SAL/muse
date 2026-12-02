"""
Compare the example data a gallery build wrote with the copies muse downloads.

Usage: ``python tools/compare_example_data.py <folder> [rtol]``, where the folder is the
``MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR`` of a serial gallery build. A value differs when
its difference exceeds ``rtol`` of the largest value of its variable.
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from muse.data import _REGISTRY, fetch_example_data
from muse.utils.utils import _open_dataset_file

# Written anew by every build, or by the environment; a change that matters shows in the values.
IGNORED_ATTRS = {"history", "date_created", "date_modified", "muse_version", "chiantipy_version"}


def differences(built, uploaded, rtol: float) -> list[str]:
    """
    What differs between two datasets, beyond ``rtol`` for floating-point values.
    """
    only = set(built.variables) ^ set(uploaded.variables)
    problems = [f"variables {sorted(only)} in one only"] if only else []
    for name in sorted(set(built.variables) & set(uploaded.variables)):
        a, b = built[name], uploaded[name]
        if a.dims != b.dims or a.shape != b.shape:
            problems.append(f"{name}: {a.dims} {a.shape} against {b.dims} {b.shape}")
        elif a.dtype.kind in "fc" and b.dtype.kind in "fc":
            x, y = a.values, b.values
            if not np.array_equal(np.isnan(x), np.isnan(y)):
                problems.append(f"{name}: NaN in other places")
            elif x.size and (worst := np.nanmax(np.abs(x - y)) / (np.nanmax(np.abs(y)) or 1)) > rtol:
                problems.append(f"{name}: differs by {worst:.2e} of its largest value")
        elif not np.array_equal(a.values, b.values):
            problems.append(f"{name}: values differ")
    attrs = (set(built.attrs) | set(uploaded.attrs)) - IGNORED_ATTRS
    problems += [f"attribute {key} differs" for key in sorted(attrs) if built.attrs.get(key) != uploaded.attrs.get(key)]
    return problems


# Above the float noise between machines (4e-6 for the VDEM), below a stale upload (2e-3 for its density).
def main(folder: str, rtol: str = "1e-5") -> int:
    built = {path.name: path for path in Path(folder).glob("*.zarr.zip")}
    failed = False
    # An empty output folder, so fetch_example_data downloads the uploaded copy.
    with tempfile.TemporaryDirectory() as empty:
        os.environ["MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR"] = empty
        for name in sorted(name for name in _REGISTRY if name.endswith(".zarr.zip")):
            if name not in built:
                print(f"{name}: not built")
                continue
            problems = differences(
                _open_dataset_file(built[name], chunked=False),
                _open_dataset_file(fetch_example_data(name), chunked=False),
                float(rtol),
            )
            print(f"{name}: " + ("; ".join(problems) if problems else "the same"))
            failed |= bool(problems)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
