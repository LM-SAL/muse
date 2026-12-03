"""
Array backends of `vdem_synthesis`.
"""

import math
import importlib.util
from typing import TYPE_CHECKING
from collections.abc import Iterator, Sequence

import numpy as np

from muse.log import logger

if TYPE_CHECKING:
    import torch

# A fixed device budget per chunk, not the free memory: the chunk size changes float32 sums.
_CHUNK_BYTES = 4 * 2**30


def _resolve_backend(device: "str | torch.device | None" = None, backend: str = "numpy") -> str:
    """
    Validate ``backend`` and return ``"numpy"`` or ``"torch"``.

    Parameters
    ----------
    device : `str`, `torch.device` or `None`, optional
        Torch device of the product (needs ``backend="torch"``), or `None` for the CPU.
    backend : `str`, optional
        ``"numpy"`` (default) or ``"torch"``.

    Raises
    ------
    ValueError
        For an unknown ``backend``, Torch or psutil not installed, or NumPy asked for a
        device. A device Torch cannot serve is reported when the arrays are placed.
    """
    if backend not in ("numpy", "torch"):
        msg = f"Unknown backend {backend!r}; choose 'numpy' or 'torch'"
        raise ValueError(msg)
    if backend == "numpy":
        if device is not None:
            msg = "The numpy backend does not support device; use backend='torch'"
            raise ValueError(msg)
        return "numpy"
    if importlib.util.find_spec(backend) is None:
        msg = (
            f"backend={backend!r} requested but Torch is not installed. Install the build "
            "matching your hardware (https://pytorch.org/get-started/locally/, or "
            "`conda install pytorch`), then retry."
        )
        raise ValueError(msg)
    if importlib.util.find_spec("psutil") is None:
        msg = f"backend={backend!r} needs psutil to measure the free memory; install the extra: pip install muse[torch]"
        raise ValueError(msg)
    return backend


def _resolve_device(device: "str | torch.device | None" = None) -> "torch.device":
    """
    The `torch.device` for ``device``.

    Parameters
    ----------
    device : `str`, `torch.device` or `None`, optional
        A device name such as ``"cpu"``, ``"cuda:0"`` or ``"mps"``; `None` for the CPU;
        or ``"auto"`` for the first of CUDA, MPS and the CPU that is available.

    Returns
    -------
    `torch.device`
        The resolved device.
    """
    import torch

    if device is None:
        return torch.device("cpu")
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")  # pragma: no cover
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")  # pragma: no cover
    return torch.device("cpu")


def _empty_device_cache(device: "torch.device") -> None:
    """
    Release the blocks the allocator of ``device`` caches, which count as allocated.

    Parameters
    ----------
    device : `torch.device`
        The device whose allocator cache to empty; the CPU has none.
    """
    import torch

    if device.type == "mps":
        torch.mps.empty_cache()  # pragma: no cover
    elif device.type == "cuda":
        torch.cuda.empty_cache()  # pragma: no cover


def _available_memory_bytes(device: "torch.device") -> int:
    """
    Bytes that ``device`` may still allocate.

    Parameters
    ----------
    device : `torch.device`
        The device to measure.

    Returns
    -------
    `int`
        The free device memory on CUDA, the smaller of the host's available memory and
        what MPS may still allocate, or the host's available memory on the CPU.
    """
    import psutil
    import torch

    if device.type == "cuda":  # pragma: no cover
        free, _ = torch.cuda.mem_get_info(device)
        return int(free)
    host_available = int(psutil.virtual_memory().available)
    if device.type == "mps":  # pragma: no cover
        recommended = int(torch.mps.recommended_max_memory())
        allocated = int(torch.mps.driver_allocated_memory())
        return max(1, min(host_available, recommended - allocated))
    return host_available


def torch_to_numpy(torch_tensor: "torch.Tensor") -> np.ndarray:
    """
    Convert a `torch.Tensor` to a `numpy.ndarray`, detached and on the CPU.

    Parameters
    ----------
    torch_tensor : `torch.Tensor`
        Torch tensor to convert.

    Returns
    -------
    `numpy.ndarray`
        The converted NumPy array.
    """
    return torch_tensor.detach().cpu().numpy()


def torch_einsum_chunks(
    vdem: np.ndarray,
    detector_response: np.ndarray,
    vdem_indices: Sequence[int],
    response_indices: Sequence[int],
    output_indices: Sequence[int],
    device: "str | torch.device | None" = None,
    *,
    max_bytes: int | None = None,
    host: bool = False,
) -> "tuple[tuple[int, ...], Iterator[tuple[tuple[slice, ...], torch.Tensor | np.ndarray]]]":
    """
    Contract ``vdem`` with ``detector_response`` in float32, a chunk at a time.

    Chunks run along the first ``vdem`` axis kept in the output and not shared with the
    response, each of at least one row and sized from a fixed device budget of 4 GiB, so
    the same inputs give the same float32 sums whatever memory is free. Only chunks that
    do not fit next to the response in the free memory of CUDA, or half of it on MPS and
    the CPU, are cut smaller, down to one row, with a warning that the sums may then
    differ in their last bits. The chunks are sized at the call and read ``vdem`` as they
    are made, so iterate at once and leave ``vdem`` as it is until the last one.

    Parameters
    ----------
    vdem, detector_response : `numpy.ndarray`
        The operands; float64 is downcast to float32.
    vdem_indices, response_indices, output_indices : `Sequence` of `int`
        Sublist-format subscripts, as for `numpy.einsum`.
    device : `str`, `torch.device` or `None`, optional
        Device of the product, as for `_resolve_device`; by default the CPU.
    max_bytes : `int`, optional
        Largest size in bytes of a float32 chunk of the product, which is at least one
        row; by default only the 4 GiB budget limits it.
    host : `bool`, optional
        `True` copies each chunk to the host. By default `False`, for a caller that
        reduces a chunk where it is made and drops it before taking the next, as the
        chunks are sized for one on the device at a time.

    Returns
    -------
    `tuple` of `int`
        Shape of the whole product.
    iterator
        ``(index, chunk)`` for each chunk: where it lies in the product, and the float32
        chunk, a `torch.Tensor` on ``device`` or, with ``host``, a `numpy.ndarray`.

    Raises
    ------
    MemoryError
        On an accelerator, if one row of the product does not fit next to the response in
        the free memory, or half of it on MPS.
    RuntimeError
        With ``host``, if MPS returned an all-zero chunk, which it does when memory runs out.
    """
    import torch

    torch_device = _resolve_device(device)
    vdem_indices, response_indices, output_indices = list(vdem_indices), list(response_indices), list(output_indices)
    logger.debug(f"Synthesis einsum on {torch_device}")
    # Cast in NumPy, one copy at most: MPS has no float64, and a Torch cast would hold the VDEM thrice.
    vdem_tensor = torch.from_numpy(np.require(vdem, dtype=np.float32, requirements="CW"))
    response_tensor = torch.from_numpy(np.require(detector_response, dtype=np.float32, requirements="CW"))
    sizes = dict(zip((*vdem_indices, *response_indices), (*vdem_tensor.shape, *response_tensor.shape), strict=True))
    shape = tuple(sizes[index] for index in output_indices)
    size = math.prod(shape)
    if not size:
        return shape, iter(())  # no row to size a chunk by
    # Not along an axis the response shares (slit): only the VDEM operand is sliced.
    axis = next(
        (i for i, index in enumerate(vdem_indices) if index in output_indices and index not in response_indices), None
    )
    n_rows = 1 if axis is None else vdem_tensor.shape[axis]
    # Twice each float32 operand and output on the device: einsum makes permuted copies.
    device_bytes_per_row = 8 * (vdem_tensor.numel() + size) // n_rows
    host_bytes_per_row = 4 * size // n_rows
    rows = [_CHUNK_BYTES // device_bytes_per_row]
    if max_bytes is not None:
        rows.append(max_bytes // host_bytes_per_row)
    # No more rows than there are, so a small product is not refused for a budget it does not use.
    rows_per_chunk = int(min(n_rows, max(1, min(rows))))
    # The allocator's cached blocks count as allocated: a solve just before would leave too little.
    _empty_device_cache(torch_device)
    free = _available_memory_bytes(torch_device)
    # CUDA may use all of it, as device_bytes_per_row already doubles; MPS shares the host's memory and returns zeros
    # when it runs out, and the host pages: they keep half spare.
    margin = 1 if torch_device.type == "cuda" else 2
    response_bytes = 8 * response_tensor.numel()
    fits = int((free // margin - response_bytes) // device_bytes_per_row)
    if fits < 1 and torch_device.type != "cpu":  # the host pages to disk rather than failing
        msg = (
            f"One row of the synthesis ({device_bytes_per_row / 1e9:.2f} GB on {torch_device}) does not fit next to "
            f"the response ({response_bytes / 1e9:.1f} GB) in {'half of ' if margin == 2 else ''}the "
            f"{free / 1e9:.2f} GB free; free some or use device='cpu'"
        )
        raise MemoryError(msg)
    if fits < rows_per_chunk:
        needed = margin * (rows_per_chunk * device_bytes_per_row + response_bytes)
        logger.warning(
            f"The synthesis needs {needed / 1e9:.2f} GB on {torch_device} for chunks of {rows_per_chunk} rows and "
            f"the response, but {free / 1e9:.2f} GB is free: it runs in chunks of {max(1, fits)} rows, so its float32 "
            "sums may differ in their last bits from a run with more free memory"
        )
        rows_per_chunk = max(1, fits)
    response_tensor = response_tensor.to(torch_device)

    def chunks() -> "Iterator[tuple[tuple[slice, ...], torch.Tensor | np.ndarray]]":
        for start in range(0, n_rows, rows_per_chunk):
            chunk = (
                vdem_tensor if axis is None else vdem_tensor.narrow(axis, start, min(rows_per_chunk, n_rows - start))
            )
            product = torch.einsum(
                chunk.to(torch_device), vdem_indices, response_tensor, response_indices, output_indices
            )
            if host:
                product = torch_to_numpy(product)
                if (
                    torch_device.type == "mps" and not product.any() and chunk.any() and response_tensor.any()
                ):  # pragma: no cover
                    # Oversubscribed unified memory: the product is right on the GPU, its copy to the host is zeros.
                    # shortcut: disjoint nonzero operands trip this too, check one row on the CPU if a real response does.
                    msg = (
                        "The synthesis copied back from MPS is all zero, which happens when memory runs out; "
                        "use device='cpu'"
                    )
                    raise RuntimeError(msg)
            index = [slice(None)] * len(shape)
            if axis is not None:
                index[output_indices.index(vdem_indices[axis])] = slice(start, start + chunk.shape[axis])
            yield tuple(index), product
            del product  # else it stays on the device while the next chunk is made

    return shape, chunks()


def torch_einsum(
    vdem: np.ndarray,
    detector_response: np.ndarray,
    vdem_indices: Sequence[int],
    response_indices: Sequence[int],
    output_indices: Sequence[int],
    device: "str | torch.device | None" = None,
) -> np.ndarray:
    """
    Contract ``vdem`` with ``detector_response`` on ``device`` in float32, in chunks.

    The chunks are those of `torch_einsum_chunks`, each copied to the host.

    Parameters
    ----------
    vdem, detector_response : `numpy.ndarray`
        The operands; float64 is downcast to float32.
    vdem_indices, response_indices, output_indices : `Sequence` of `int`
        Sublist-format subscripts, as for `numpy.einsum`.
    device : `str`, `torch.device` or `None`, optional
        Device of the product, as for `_resolve_device`; by default the CPU.

    Returns
    -------
    `numpy.ndarray`
        The float32 product, on the host.

    Raises
    ------
    MemoryError
        If one row of the product does not fit next to the response on an accelerator.
    RuntimeError
        If MPS returned an all-zero product, which it does when memory runs out.
    """
    shape, chunks = torch_einsum_chunks(
        vdem, detector_response, vdem_indices, response_indices, output_indices, device, host=True
    )
    out = np.empty(shape, dtype=np.float32)
    for index, product in chunks:
        out[index] = product
    return out
