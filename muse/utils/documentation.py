import os
from pathlib import Path
from collections.abc import Callable

__all__ = ["format_docstring"]


def format_docstring[F: Callable](defaults_name: str, /, **param_to_field: str) -> Callable[[F], F]:
    """
    Decorator that fills ``{placeholders}`` in a docstring with fields of a defaults
    object: the attribute path, linked to the field on the defaults class, and the value
    at import time.

    Parameters
    ----------
    defaults_name : `str`
        Name of a defaults object in `muse.variables`, e.g. ``"DEFAULTS_MUSE"``.
    **param_to_field
        Field name (`str`) for each placeholder. A misspelled name fails at import time.

    Notes
    -----
    The path links to the field on the defaults class.
    """
    from muse import variables  # NOQA: PLC0415

    defaults = getattr(variables, defaults_name)
    schema = type(defaults)
    schema_path = f"{schema.__module__}.{schema.__qualname__}"
    substitutions = {
        param: f":attr:`{defaults_name}.{field} <{schema_path}.{field}>` = ``{getattr(defaults, field)}``"
        for param, field in param_to_field.items()
    }

    def format_doc(f: F) -> F:
        if f.__doc__:
            f.__doc__ = f.__doc__.format(**substitutions)
        return f

    return format_doc


def _own_gallery_output(gallery_conf: dict, fname: str | None) -> None:
    """
    Give the gallery example ``fname`` an output folder of its own; a sphinx-gallery
    ``reset_modules`` hook for a parallel build.

    An example then reads the uploaded data, not the output of another example, which in
    a parallel build may not exist yet.
    """
    if fname is not None:
        folder = Path(gallery_conf["src_dir"]) / "_build" / "example_outputs" / Path(fname).stem
        os.environ["MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR"] = str(folder)
