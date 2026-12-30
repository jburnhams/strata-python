"""In-process wrapper around the bundled MIT `meshopt_simplifier.wasm` via `wasmtime`.

Runs `zeux/meshoptimizer` 1.2 directly inside Python with zero Node.js, subprocesses, or network calls.
The compiled WASM module is cached once per process; each thread gets its own `Store`/`Instance` so
calls are thread-safe and `sbrk` allocations are always unwound in a `finally` block."""

# wasmtime exposes dynamic WASM exports without full static signatures.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import struct
import threading
from pathlib import Path
from typing import Any, cast

import numpy as np
import wasmtime
from numpy.typing import NDArray

LOCK_BORDER = 1
SPARSE = 2
ERROR_ABSOLUTE = 4
PRUNE = 8
REGULARIZE = 16

_WASM_PATH = Path(__file__).resolve().parent / "data" / "meshopt_simplifier.wasm"
_MODULE_LOCK = threading.Lock()
_module_cache: tuple[wasmtime.Engine, wasmtime.Module] | None = None
_LOCAL = threading.local()


def _module() -> tuple[wasmtime.Engine, wasmtime.Module]:
    global _module_cache
    if _module_cache is None:
        with _MODULE_LOCK:
            if _module_cache is None:
                engine = wasmtime.Engine()
                module = wasmtime.Module(engine, _WASM_PATH.read_bytes())
                _module_cache = (engine, module)
    return _module_cache


def _runtime() -> tuple[wasmtime.Store, Any, dict[str, Any]]:
    cached = getattr(_LOCAL, "runtime", None)
    if cached is None:
        engine, module = _module()
        store = wasmtime.Store(engine)
        instance = wasmtime.Instance(store, module, [])
        raw_exports = instance.exports(store)
        exports = cast(dict[str, Any], dict(raw_exports.items()))
        exports["__wasm_call_ctors"](store)
        cached = (store, exports["memory"], exports)
        _LOCAL.runtime = cached
    return cached


def heap_used() -> int:
    store, _mem, exports = _runtime()
    return int(exports["sbrk"](store, 0))


def simplify(
    indices: NDArray[Any],
    positions: NDArray[Any],
    target_index_count: int,
    target_error: float,
    *,
    options: int = 0,
) -> tuple[NDArray[np.uint32], float]:
    """Run `meshopt_simplify`, returning `(new_indices_u32, achieved_error)`."""
    idx = np.ascontiguousarray(indices, dtype="<u4").reshape(-1)
    pos = np.ascontiguousarray(positions, dtype="<f4").reshape(-1, 3)
    if idx.size < 3 or pos.shape[0] == 0:
        return idx.copy().astype(np.uint32, copy=False), 0.0
    target = min(max(0, int(target_index_count) // 3 * 3), idx.size)
    store, mem, exports = _runtime()
    sbrk = exports["sbrk"]
    fn = exports["meshopt_simplify"]
    base = int(sbrk(store, 0))
    try:
        # Allocate every region before writing: sbrk may grow linear memory and move buffers.
        te = int(sbrk(store, 4))
        ti = int(sbrk(store, idx.size * 4))
        sp = int(sbrk(store, pos.nbytes))
        si = int(sbrk(store, idx.nbytes))
        mem.write(store, pos.tobytes(), sp)
        mem.write(store, idx.tobytes(), si)
        count = int(fn(store, ti, si, idx.size, sp, pos.shape[0], 12, target, float(target_error), int(options), te))
        out = np.frombuffer(mem.read(store, ti, ti + count * 4), dtype="<u4").copy()
        err = float(struct.unpack("<f", mem.read(store, te, te + 4))[0])
    finally:
        sbrk(store, base - int(sbrk(store, 0)))
    return out.astype(np.uint32, copy=False), err


def simplify_with_attributes(
    indices: NDArray[Any],
    positions: NDArray[Any],
    attributes: NDArray[Any],
    weights: NDArray[Any],
    target_index_count: int,
    target_error: float,
    *,
    options: int = 0,
) -> tuple[NDArray[np.uint32], float]:
    """Run `meshopt_simplifyWithAttributes`, preserving vertex attributes (UVs, colors)."""
    idx = np.ascontiguousarray(indices, dtype="<u4").reshape(-1)
    pos = np.ascontiguousarray(positions, dtype="<f4").reshape(-1, 3)
    attr = np.ascontiguousarray(attributes, dtype="<f4")
    w = np.ascontiguousarray(weights, dtype="<f4").reshape(-1)
    if idx.size < 3 or pos.shape[0] == 0:
        return idx.copy().astype(np.uint32, copy=False), 0.0
    if attr.ndim != 2 or attr.shape != (pos.shape[0], w.size):
        raise ValueError(f"Expected attributes shape ({pos.shape[0]}, {w.size}); got {attr.shape}.")
    if not 1 <= w.size <= 32:
        raise ValueError(f"meshoptimizer supports 1 to 32 attribute weights; got {w.size}.")
    target = min(max(0, int(target_index_count) // 3 * 3), idx.size)
    attr_count = w.size
    store, mem, exports = _runtime()
    sbrk = exports["sbrk"]
    fn = exports["meshopt_simplifyWithAttributes"]
    base = int(sbrk(store, 0))
    try:
        te = int(sbrk(store, 4))
        ti = int(sbrk(store, idx.size * 4))
        sp = int(sbrk(store, pos.nbytes))
        sa = int(sbrk(store, attr.nbytes))
        sw = int(sbrk(store, w.nbytes))
        si = int(sbrk(store, idx.nbytes))
        mem.write(store, pos.tobytes(), sp)
        mem.write(store, attr.tobytes(), sa)
        mem.write(store, w.tobytes(), sw)
        mem.write(store, idx.tobytes(), si)
        count = int(
            fn(
                store,
                ti,
                si,
                idx.size,
                sp,
                pos.shape[0],
                12,
                sa,
                attr_count * 4,
                sw,
                attr_count,
                0,
                target,
                float(target_error),
                int(options),
                te,
            )
        )
        out = np.frombuffer(mem.read(store, ti, ti + count * 4), dtype="<u4").copy()
        err = float(struct.unpack("<f", mem.read(store, te, te + 4))[0])
    finally:
        sbrk(store, base - int(sbrk(store, 0)))
    return out.astype(np.uint32, copy=False), err


def simplify_scale(positions: NDArray[Any]) -> float:
    """Return `meshopt_simplifyScale`: the reference radius used for relative target errors."""
    pos = np.ascontiguousarray(positions, dtype="<f4").reshape(-1, 3)
    if pos.shape[0] == 0:
        return 0.0
    store, mem, exports = _runtime()
    sbrk = exports["sbrk"]
    fn = exports["meshopt_simplifyScale"]
    base = int(sbrk(store, 0))
    try:
        sp = int(sbrk(store, pos.nbytes))
        mem.write(store, pos.tobytes(), sp)
        return float(fn(store, sp, pos.shape[0], 12))
    finally:
        sbrk(store, base - int(sbrk(store, 0)))
