# AGENTS.md

Guidance for AI agents in repo. Keep changes minimal, typed-by-units, tested. When in doubt, match surrounding code.

## Project

`muse` — Python library for the MUSE (Multi-slit Solar Explorer) mission: builds instrument responses, synthesizes spectra from solar simulations and analyzes them. It does not read observations yet. Pre-alpha. Core domain objects = `xarray` datasets carrying `astropy.units` quantities. Repo: `LM-SAL/muse`.

## Environment & commands

Dev env = **micromamba** env named `muse` (under your `$MAMBA_ROOT_PREFIX/envs/`). Run commands through it — do **not** assume bare `python`:

```bash
micromamba run -n muse python -m pytest muse/tests/test_variables.py -q   # one test file
micromamba run -n muse python -m pytest muse -q                           # package tests
micromamba activate muse                                                  # or activate the shell
tox -e py314                                                              # full env (matrix: py313/314)
tox -e build_docs                                                         # build Sphinx docs
```

- `tox` builds its environments under `.tox/` with `tox-uv`, from `pyproject.toml` (no lock file). They are **not** dev env — don't rely on them for ad-hoc commands.
- Python ≥ 3.13 (CI runs 3.13, 3.14).
- Lint/format = **ruff** (config in `.ruff.toml`), run via pre-commit:
  ```bash
  pre-commit run --all-files          # full hook list in .pre-commit-config.yaml
  ```
  Ruff may not be on `PATH` outside pre-commit; prefer hook. docformatter owns docstring wrapping (multi-line summary style) — don't hand-wrap docstrings, let the hook reflow them.

## Repo layout

Current layout; new code should follow it.

```
muse/                  package
  variables.py         instrument defaults as InstrumentDefaults instances (DEFAULTS_MUSE)
  variables_schema.py  attrs schema + immutability/units machinery (InstrumentDefaults, FrozenDict)
  log.py               loguru logger; import-time torch-free
  utils/               cross-cutting helpers (documentation.py = format_docstring, ...)
  <subpkg>/tests/      tests live next to the code they cover
  tests/helpers.py     fake data builders (fake_vdem/fake_response style)
  conftest.py          shared pytest fixtures
docs/                  Sphinx sources
changelog/             towncrier news fragments (for changes a user must know of)
examples/              sphinx-gallery scripts (looser lint rules)
```

## Code conventions

- **`__all__`** in every public implementation module; keep accurate when adding/removing public names.
- **Each user-facing subpackage `__init__` is the facade**: explicit re-exports plus `__all__`; implementation modules stay private.
- **Docstrings: numpy style** (`pydocstyle convention = numpy`) with `Parameters`/`Returns`. Use `@format_docstring("DEFAULTS_MUSE", param="field_name")` decorator (`muse.utils.documentation`) to inject default values into docstrings — maps `{placeholder}` to field name on named defaults object.
- **Citations:** add the work to `docs/references.bib` (key `firstauthor_year`; for software its paper, else its Zenodo DOI under the package name) and cite it with ``:cite:p:`key` `` or ``:cite:t:`key` `` (`sphinxcontrib-bibtex`) in docs, gallery examples and docstrings — no inline paper links. An unknown key fails the docs build.
- **Errors:** assign message to `msg` variable, then raise (ruff `EM`):
  ```python
  msg = f"Unsupported restype {restype!r}"
  raise ValueError(msg)
  ```
- **Logging:** `from muse.log import logger` (loguru). No `print` in library code. `change_logging_level` is an app-level convenience that replaces all Loguru sinks — for user scripts/notebooks only; never call it from library code or at import.
- **Immutable config:** instrument parameters live on frozen attrs class `InstrumentDefaults`; create variants with `attrs.evolve`, never by mutation.
- **mixedCase allowed for science names** (`logT`, `pixel_width_CI`, `doppler_velocity`) — ruff `N8xx` intentionally relaxed. Follow existing names; don't "fix" to snake_case.
- **Line length 120**, double quotes, ruff-format owns formatting (don't hand-format).
- Keep module import cheap: **lazy-import heavy optional deps** (`torch`, `ChiantiPy`) inside functions where module imported at package init. Ruff's `TID253` enforces this for `torch`, `ChiantiPy`, `fiasco`, `matplotlib`, `aiapy`, `joblib` and `psutil` (tests, examples and docs are exempt); a leaf submodule not imported by any package `__init__` may import one at top level with `# noqa: TID253` and the reason. The `sdist_verify` CI job imports every package from an install without extras. On `ImportError`, point at the extra (e.g. `pip install muse[chianti]`).

## Units & data model

- **Read `docs/design.rst` before changing code that builds or returns a dataset.** It holds the rules, with their reasons, on units in attrs, immutable datasets and their two finalizers, host xarray options and lineage.
- Primary containers = `xarray.Dataset`/`DataArray`. Spatial/spectral axes have conventional names: `x`, `y`, `slit`, `step`, `logT`, `doppler_velocity`, `channel`, `line`, `detector_x_pixel`, `detector_wavelength`, `transition`, `logD`.
- Functions returning dataset record provenance via `add_history(ds, locals(), func)`; preserve when editing pipeline functions — recorded call string asserted in some tests.
- **For large data, stay lazy** (dask-backed chunked zarr): operations build lazy graph, memory stays bounded, originals untouched until `.compute()`/write.

## Testing

- `pytest` with `pytest.ini`. **Warnings are errors** (`filterwarnings = error`) — new `DeprecationWarning` fails CI; fix it or add justified ignore with comment/issue link.
- Doctest collection is on for docstrings and `.rst` (`doctest_plus`, `--doctest-rst`); there are none today, and a `>>>` example you add runs as a test.
- Tests live in `muse/<subpkg>/tests/test_*.py`. Build inputs from `muse/tests/helpers.py` fakes + `conftest.py` fixtures; avoid real data files.
- `remote_data`/`online` markers gate network tests (`remote_data_strict = true`); `chianti` gates tests requiring a local CHIANTI database; default runs exclude all of them. `mpl_image_compare` applied via `figure_test` decorator, not by hand.
- In `test_*.py`, `assert` and `N806` allowed (relaxed in `.ruff.toml`).

## Changelog & PRs

- A towncrier fragment is for a change a user must know of: one that breaks their code or the files they read, a new capability, or different numbers from a standard run. Write one or two full sentences for users in `changelog/<PR#>.<type>.rst`, once the PR number exists; the types are in `changelog/README.rst`.
- **Most PRs get none.** No fragment for a new keyword or helper, a fix on a path no default takes or of small effect, a fixed crash, figure or message, a faster or leaner function, a test, CI or tooling, a moved pin, removed dead code, or a change to something new since the last release (its own fragment covers it). Label such a PR `No Changelog Entry Needed` (the label gilesbot accepts, set in `pyproject.toml`) rather than adding a `trivial` fragment.

- Commit/PR work on branch, not `main`. Keep diffs small and focused.

## Gotchas

- CHIANTI (`muse/instrument/atomic/`): the ChiantiPy backend needs the `[chianti]` extra + `XUVTOP` env var pointing at a local CHIANTI database; the fiasco backend needs the `[fiasco]` extra + fiasco's own HDF5 database. Live ChiantiPy and fiasco tests are `chianti`-marked and run in a dedicated CI job (`chianti` in `ci.yaml`) that downloads/caches both databases and fails if either backend or database is missing; locally they skip without them; validation tests run offline without either.
- Gallery examples listed in `UNRUN` in `docs/conf.py` (such as `examples/synthesis_tutorial/01_create_vdem.py`) are rendered without execution in the default docs build and on Read the Docs, but the `chianti` CI job runs them (`tox -e build_docs-fullgallery`). Skip or unskip an example by editing that list: its file name and page address stay. Run a changed listed example in full before pushing; tutorial 01 needs the MURaM snapshot from `fetch_example_data("flare_nature_astro")` (1.4 GB).
- `.history/` = editor backup noise — ignore; excluded from pytest.
- Import order belongs to the isort pre-commit hook, configured in `.isort.cfg`; ruff's `I` rules are off (`.ruff.toml`).
- `muse/_version.py` generated by setuptools-scm — never edit by hand.
