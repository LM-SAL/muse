# Configuration file for the Sphinx documentation builder.
#
# This file does only contain a selection of the most common options. For a
# full list see the documentation:
# http://www.sphinx-doc.org/en/master/config

import datetime as dt
import faulthandler
import os
import socket
from pathlib import Path

from packaging.version import Version

# -- Read the Docs Specific Configuration --------------------------------------

# This needs to be done before anything is imported
# tqdm reads TQDM_* at import time; keep progress bars out of the captured gallery output.
os.environ.setdefault("TQDM_DISABLE", "1")
on_rtd = os.environ.get("READTHEDOCS", None) == "True"
if on_rtd:
    os.environ["SUNPY_CONFIGDIR"] = "/home/docs/"
    os.environ["HOME"] = "/home/docs/"
    os.environ["LANG"] = "C"
    os.environ["LC_ALL"] = "C"
    os.environ["PARFIVE_HIDE_PROGRESS"] = "True"
    # Dump every thread's stack before Read the Docs' 900 s kill, which keeps no output.
    faulthandler.dump_traceback_later(760, exit=True)
    limits = {name: Path(f"/sys/fs/cgroup/{name}") for name in ("cpu.max", "memory.max")}
    print(  # noqa: T201 - the builder's size, shown nowhere else
        f"Builder: {os.cpu_count()} CPUs, {len(os.sched_getaffinity(0))} usable,",
        *(f"{name} {path.read_text().strip()}" for name, path in limits.items() if path.exists()),
        flush=True,
    )
# Fail stalled downloads (sunpy's data manager has no total timeout); parallel gallery workers get only parfive's.
socket.setdefaulttimeout(30)
os.environ.setdefault("PARFIVE_TOTAL_TIMEOUT", "60")

# -- Project information -----------------------------------------------------

# The full version, including alpha/beta/rc tags
from muse import __version__

_version = Version(__version__)
version = release = str(_version)
# Avoid "post" appearing in version string in rendered docs
if _version.is_postrelease:
    version = release = _version.base_version
# Avoid long githashes in rendered Sphinx docs
elif _version.is_devrelease:
    version = release = f"{_version.base_version}.dev{_version.dev}"
is_development = _version.is_devrelease
is_release = not (_version.is_prerelease or _version.is_devrelease)

project = "muse"
author = "MUSE Instrument Team @ LMSAL"
copyright = f"{dt.datetime.now(dt.UTC).year}, {author}"  # NOQA: A001

from muse.log import change_logging_level

change_logging_level("INFO")

# -- General configuration ---------------------------------------------------

# Wrap large function/method signatures
maximum_signature_line_length = 80

extensions = [
    "matplotlib.sphinxext.plot_directive",
    "sphinx_automodapi.automodapi",
    "sphinx_automodapi.smart_resolver",
    "sphinx_changelog",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_gallery.gen_gallery",
    "sphinx.ext.autodoc",
    "sphinx.ext.coverage",
    "sphinx.ext.doctest",
    "sphinx.ext.inheritance_diagram",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinxext.opengraph",
    "sphinx_autodoc_typehints",
    "sphinxcontrib.bibtex",
]

# Register the template for the robots.txt
html_extra_path = ["robots.txt"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# The suffix(es) of source filenames.
source_suffix = {".rst": "restructuredtext"}

# The master toctree document.
master_doc = "index"

# Treat everything in single ` as a Python reference.
default_role = "py:obj"

# Enable and configure nitpicky mode
nitpicky = True
# This is not used. See docs/nitpick-exceptions file for the actual listing.
nitpick_ignore = []
with Path("nitpick-exceptions").open() as nitpick_exceptions:
    for line in nitpick_exceptions:
        if line.strip() == "" or line.startswith("#"):
            continue
        dtype, target = line.split(None, 1)
        target = target.strip()
        nitpick_ignore.append((dtype, target))

# -- Options for intersphinx extension ---------------------------------------

intersphinx_timeout = 30  # seconds per reply; the default waits forever
intersphinx_mapping = {
    "python": (
        "https://docs.python.org/3/",
        (None, "https://www.astropy.org/astropy-data/intersphinx/python3.inv"),
    ),
    "numpy": (
        "https://numpy.org/doc/stable/",
        (None, "https://www.astropy.org/astropy-data/intersphinx/numpy.inv"),
    ),
    "torch": ("https://pytorch.org/docs/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
    "astropy": ("https://docs.astropy.org/en/stable/", None),
    "sunpy": ("https://docs.sunpy.org/en/stable/", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
    "attrs": ("https://www.attrs.org/en/stable/", None),
    "aiapy": ("https://aiapy.readthedocs.io/en/stable/", None),
}

# -- Options for sphinxcontrib-bibtex ------------------------------------------

bibtex_bibfiles = ["references.bib"]
# "Cheung et al. [2019]" in the text instead of a label such as [CRC+19]
bibtex_reference_style = "author_year"

# -- Options for sphinxext-opengraph ------------------------------------------

ogp_image = "https://raw.githubusercontent.com/LM-SAL/muse/main/docs/_static/muse_logo.png"
ogp_use_first_image = True
ogp_description_length = 160
ogp_custom_meta_tags = ('<meta property="og:ignore_canonical" content="true" />',)

# -- Options for sphinx-copybutton ---------------------------------------------

# Python Repl + continuation, Bash, ipython and qtconsole + continuation, jupyter-console + continuation
copybutton_prompt_text = r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.\.\.: | {5,8}: "
copybutton_prompt_is_regexp = True

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
html_theme = "pydata_sphinx_theme"
html_show_sourcelink = False

html_title = f"muse {version}"
html_theme_options = {
    "github_url": "https://github.com/LM-SAL/muse",
    "header_links_before_dropdown": 4,
}
if is_development:
    html_theme_options["announcement"] = (
        "This is documentation for an unreleased development version of <code>muse</code>."
    )

html_static_path = ["_static"]
_logo = Path(__file__).parent / "_static" / "muse_logo.png"
if _logo.exists():
    html_theme_options["logo"] = {
        "text": version,
        "image_light": f"_static/{_logo.name}",
        "image_dark": f"_static/{_logo.name}",
    }

# Render inheritance diagrams in SVG
graphviz_output_format = "svg"

graphviz_dot_args = [
    "-Nfontsize=10",
    "-Nfontname=Helvetica Neue, Helvetica, Arial, sans-serif",
    "-Efontsize=10",
    "-Efontname=Helvetica Neue, Helvetica, Arial, sans-serif",
    "-Gfontsize=10",
    "-Gfontname=Helvetica Neue, Helvetica, Arial, sans-serif",
]


# By default, when rendering docstrings for classes, sphinx.ext.autodoc will
# make docs with the class-level docstring and the class-method docstrings,
# but not the __init__ docstring, which often contains the parameters to
# class constructors across the scientific Python ecosystem. The option below
# will append the __init__ docstring to the class-level docstring when rendering
# the docs. For more options, see:
# https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html#confval-autoclass_content
autoclass_content = "both"

# -- Other options ----------------------------------------------------------

gallery_mode = os.environ.get("MUSE_GALLERY_MODE", "unskipped")
gallery_parallel = int(os.environ.get("MUSE_GALLERY_PARALLEL", "1"))
# Shown unrun by default (they need CHIANTI or a large download), listed by name so their URLs stay.
UNRUN = ("00_prepare_chianti_line_lists", "01_create_vdem", "03_prepare_chianti_line_lists")
sphinx_gallery_conf = {
    "backreferences_dir": str(Path("generated") / "modules"),
    "filename_pattern": ".*" if gallery_mode == "all" else rf"^(?!.*[/\\](?:{'|'.join(UNRUN)})\.py$)",
    "examples_dirs": str(Path("..") / "examples"),
    "subsection_order": [
        "../examples/synthesis_tutorial",
        "../examples/other_instruments",
    ],
    # String FQN keeps sphinx_gallery_conf picklable so Sphinx can cache it
    "within_subsection_order": "sphinx_gallery.sorting.FileNameSortKey",
    "gallery_dirs": str(Path("generated") / "gallery"),
    "abort_on_example_error": False,
    "plot_gallery": gallery_mode != "none",
    "remove_config_comments": True,
    "doc_module": ("muse"),
    "only_warn_on_example_error": True,
    "matplotlib_animations": True,
    # sphinx-gallery cannot measure memory in parallel mode and warns if asked
    # to; with sphinx-build -W that warning fails the build, so disable it
    # ourselves. Keep parallel=1 (serial) on RAM-limited builders like RTD.
    "show_memory": gallery_parallel == 1,
    "parallel": gallery_parallel,
    # In parallel, examples run in no set order: each writes to a folder of its own and reads the uploaded data.
    "reset_modules": ("matplotlib", "muse.utils.documentation._own_gallery_output")
    if gallery_parallel > 1
    else ("matplotlib",),
}


# -- Custom autodoc rendering ------------------------------------------------
def _append_defaults_repr(app, what, name, obj, options, lines):  # NOQA: ARG001
    # The docs/api pages are generated by automodapi, so per-object autodoc options
    # like :no-value: cannot live in checked-in rst. Instead, any module-level
    # variable can opt out of its ``= <value>`` annotation by putting
    # ``:meta hide-value:`` in its docstring (DEFAULTS_MUSE does this).

    # Sphinx collapses newlines in ``autodata`` value annotations, so we append
    # the itemized repr as a readable code block instead.
    from muse.variables_schema import InstrumentDefaults  # NOQA: PLC0415

    if isinstance(obj, InstrumentDefaults):
        lines.extend(["", ".. code-block:: text", ""])
        lines.extend(f"    {line}" for line in repr(obj).splitlines())
        lines.append("")


def setup(app):
    app.connect("autodoc-process-docstring", _append_defaults_repr)
