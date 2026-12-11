import importlib.util

import pytest

from muse.synthesis._backends import _resolve_backend, _resolve_device


@pytest.mark.parametrize(
    ("device", "backend", "missing", "match"),
    [
        (None, "cupy", (), "Unknown backend"),
        ("cpu", "numpy", (), "numpy backend does not support device"),
        (None, "torch", ("torch", "psutil"), "Torch is not installed"),
        (None, "torch", ("psutil",), r"pip install muse\[torch\]"),
    ],
)
def test_resolve_backend_rejects(device, backend, missing, match, monkeypatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *_: None if name in missing else object())
    with pytest.raises(ValueError, match=match):
        _resolve_backend(device, backend)


def test_resolve_device_resolves_a_name_and_auto() -> None:
    torch = pytest.importorskip("torch")
    assert _resolve_device("meta") == torch.device("meta")
    # "auto" gives a device on every machine; which one depends on the hardware.
    assert isinstance(_resolve_device("auto"), torch.device)
