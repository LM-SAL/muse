"""
Check that every example-data file muse downloads from muse-data has the registry's hash
there.

Usage: ``python tools/check_example_data.py [release | --frozen]``, by default the
``main`` release; ``--frozen`` checks the release ``_DATA_RELEASE`` names, as a muse
release reads it.
"""

import os
import ast
import sys
import json
import urllib.error
import urllib.request
from pathlib import Path

REGISTRY = Path(__file__).parents[1] / "muse" / "data" / "__init__.py"
API = "https://api.github.com/repos/LM-SAL/muse-data/releases/tags/{}"


def read_registry() -> tuple[dict[str, str], str | None]:
    """
    The SHA-256 of each file muse downloads from muse-data, by asset name, and the
    release ``_DATA_RELEASE`` names.
    """
    hashes, frozen = {}, None
    for node in ast.parse(REGISTRY.read_text()).body:
        if not (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)):
            continue
        if node.targets[0].id == "_ZARR_HASHES":
            hashes |= ast.literal_eval(node.value)
        elif node.targets[0].id == "_DATA_RELEASE":
            frozen = ast.literal_eval(node.value)
        elif node.targets[0].id == "_REGISTRY":
            for url, checksum, _ in (entry.elts for entry in node.value.values):
                # Only f"{_EXAMPLE_DATA_URL}<asset>" is on muse-data; other files are hosted elsewhere.
                if isinstance(url, ast.JoinedStr) and len(url.values) == 2:
                    hashes[url.values[1].value] = checksum.value.removeprefix("sha256:")
    if not hashes:
        sys.exit(f"Found no example-data file in {REGISTRY}; update this script to its layout")
    return hashes, frozen


def release_hashes(release: str) -> dict[str, str]:
    """
    The SHA-256 GitHub reports for each asset of a muse-data release.
    """
    request = urllib.request.Request(API.format(release), headers={"Accept": "application/vnd.github+json"})
    if token := os.environ.get("GITHUB_TOKEN"):
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            assets = json.load(response)["assets"]
    except urllib.error.URLError as err:
        sys.exit(f"Cannot read muse-data's {release} release: {err}")
    return {asset["name"]: (asset.get("digest") or "").removeprefix("sha256:") for asset in assets}


def main(release: str = "main") -> int:
    hashes, frozen = read_registry()
    if release == "--frozen":
        if frozen is None:
            sys.exit("_DATA_RELEASE names no muse-data release")
        release = frozen
    served = release_hashes(release)
    problems = [
        f"{name}: not in muse-data's {release} release" if name not in served else f"{name}: {release} has another file"
        for name, checksum in sorted(hashes.items())
        if served.get(name) != checksum
    ]
    for problem in problems:
        print(problem, file=sys.stderr)
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
