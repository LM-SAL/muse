import os
from pathlib import Path
from collections.abc import Callable

__all__ = ["format_docstring"]


def format_docstring[F: Callable](**param_to_field: str) -> Callable[[F], F]:
    """
    Decorator that fills ``{placeholders}`` in a docstring with fields of
    `muse.variables.DEFAULTS_MUSE`: the attribute path, linked to the field on the
    defaults class, and the value at import time.

    Parameters
    ----------
    **param_to_field
        Field name (`str`) for each placeholder. A misspelled name fails at import time.
    """
    from muse.variables import DEFAULTS_MUSE  # NOQA: PLC0415

    schema = type(DEFAULTS_MUSE)
    schema_path = f"{schema.__module__}.{schema.__qualname__}"
    substitutions = {
        param: f":attr:`DEFAULTS_MUSE.{field} <{schema_path}.{field}>` = ``{getattr(DEFAULTS_MUSE, field)}``"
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
