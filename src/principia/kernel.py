"""Rust sampling routines and autograd bindings for stream-ordered CUDA and HIP kernels."""

from __future__ import annotations

import ctypes as ct
import os
import shutil
import subprocess
import sysconfig
from functools import cache
from pathlib import Path

import numpy as np
import torch


@cache
def _supported_arch(device: torch.device) -> bool:
    if torch.version.hip:
        return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx1201"
    return torch.cuda.get_device_capability(device) >= (8, 0)


def supports_cuda_kernels(tensor: torch.Tensor) -> bool:
    """The modality projection uses NVIDIA-specific matrix instructions."""
    return tensor.is_cuda and torch.version.hip is None and _supported_arch(tensor.device)


def supports_core_kernels(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and _supported_arch(tensor.device)


@cache
def kernel_path() -> Path:
    """Use the wheel's library or let Cargo check the source dependencies once per process."""
    package = Path(__file__).resolve().parent
    crate = package.parents[1] / "rust/principia_kernel"
    manifest = crate / "Cargo.toml"
    if not manifest.is_file():
        return package / "_principia_kernel.so"
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")
    target = crate / "target"
    subprocess.run([cargo, "build", "--quiet", "--release", "--locked", "--offline",
                    "--manifest-path", str(manifest), "--target-dir", str(target)], check=True)
    return target / "release/libprincipia_kernel.so"


@cache
def _library():
    lib = ct.CDLL(str(kernel_path()))
    ptr, size = ct.c_void_p, ct.c_size_t
    lib.extract_quads_i64.argtypes = [ptr, size, ptr, size, ct.c_bool, ptr, size]
    lib.extract_quads_i64.restype = size
    lib.pack_somatic_pairs.argtypes = [ptr, ptr, ptr, ptr, size, size, size, ptr]
    lib.pack_somatic_pairs.restype = size
    lib.launch_model_kernel.argtypes = [ct.c_bool, ct.c_char_p, ct.c_char_p, ct.c_uint, ct.c_uint, ct.c_uint,
                                        ct.c_int, ct.c_uint64, ct.POINTER(ct.c_uint64), size]
    lib.launch_model_kernel.restype = ct.c_int
    lib.kernel_error.restype = ct.c_char_p
    return lib


def extract_quads_i64(pos, neg, limit, *, first_only=False):
    """Positive edge triples and neutral triples sorted by their canonical endpoint pair."""
    limit = int(limit)
    if limit <= 0:
        return np.empty((0, 4), dtype=np.int64)
    pos = np.require(pos, dtype=np.int64, requirements=("C", "A")).reshape(-1, 3)
    neg = np.require(neg, dtype=np.int64, requirements=("C", "A")).reshape(-1, 3)
    out = np.empty((limit, 4), dtype=np.int64)
    n = _library().extract_quads_i64(pos.ctypes.data, len(pos), neg.ctypes.data, len(neg),
                                    bool(first_only), out.ctypes.data, limit)
    return out[:n]


def pack_somatic_pairs(tile, target, weight, n_tiles, per_tile, rng):
    n_tiles, per_tile = int(n_tiles), int(per_tile)
    if n_tiles < 1 or per_tile < 1:
        raise ValueError("Somatic tile counts and per-tile pair caps must be positive")
    tile = np.require(tile, dtype=np.int64, requirements=("C", "A"))
    target = np.require(target, dtype=np.float64, requirements=("C", "A"))
    weight = np.require(weight, dtype=np.float64, requirements=("C", "A"))
    if tile.ndim != 1 or target.shape != tile.shape or weight.shape != tile.shape:
        raise ValueError("Expected aligned 1D somatic pair arrays")
    order = np.require(rng.permutation(len(tile)), dtype=np.int64, requirements=("C", "A"))
    out = np.empty(min(len(tile), n_tiles * per_tile), dtype=np.int64)
    n = _library().pack_somatic_pairs(tile.ctypes.data, target.ctypes.data, weight.ctypes.data,
                                     order.ctypes.data, len(tile), n_tiles, per_tile, out.ctypes.data)
    return torch.from_numpy(out[:n])


@cache
def _rtc():
    path = "_rocm_sdk_core/lib/libhiprtc.so.7" if torch.version.hip else "nvidia/cu13/lib/libnvrtc.so.13"
    bundled = Path(sysconfig.get_path("purelib")) / path
    return os.fsencode(bundled if bundled.is_file() else bundled.name)


def _launch(name, grid, threads, *args):
    if not all(grid):
        return
    devices = {x.device for x in args if isinstance(x, torch.Tensor)}
    if len(devices) != 1 or (device := devices.pop()).type != "cuda":
        raise ValueError("Native kernel arguments must share one GPU")
    lib = _library()
    with torch.cuda.device(device):
        params = (ct.c_uint64 * len(args))(*(x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args))
        stream = torch.cuda.current_stream(device).cuda_stream
        dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
        if lib.launch_model_kernel(bool(torch.version.hip), _rtc(), name.encode(), *grid, threads,
                                   dev_idx, stream, params, len(params)):
            raise RuntimeError(lib.kernel_error().decode())


def _blocks(n, threads=256):
    return (n + threads - 1) // threads


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed):
        p = packed.contiguous()
        width = p.shape[-1] // 2
        out = p.new_empty((*p.shape[:-1], width))
        ctx.save_for_backward(p)
        _launch("swiglu", (out.numel() // width, _blocks(width)), 256, p, out, width, p.dtype == torch.bfloat16)
        return out

    @staticmethod
    def backward(ctx, dy):
        p, = ctx.saved_tensors
        dp = torch.empty_like(p)
        width = p.shape[-1] // 2
        _launch("swiglu_grad", (dy.numel() // width, _blocks(width)), 256, p, dy.contiguous(), dp,
                width, p.dtype == torch.bfloat16)
        return dp


class _Rms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, w):
        z, w = z.contiguous(), w.contiguous()
        d = z.shape[-1]
        rows = z.numel() // d
        out, r = torch.empty_like(z), w.new_empty((rows,))
        _launch("rms", (rows, 1), 128, z, w, out, r, d, z.dtype == torch.bfloat16)
        ctx.save_for_backward(z, w, r)
        return out

    @staticmethod
    def backward(ctx, dy):
        z, w, r = ctx.saved_tensors
        dy = dy.contiguous()
        rows, d = r.numel(), z.shape[-1]
        dz, dw = torch.empty_like(z), w.new_empty((_blocks(rows, 32), d))
        bf = z.dtype == torch.bfloat16
        _launch("rms_grad", (rows, 1), 128, z, w, dy, r, dz, d, bf)
        _launch("rms_weight", (len(dw), _blocks(d, 128)), 128, z, dy, r, dw, rows, d, bf)
        return dz, dw.sum(0)


@torch.compiler.disable
def fused_rms(z, w):
    if (not z.is_cuda or z.dtype not in (torch.float32, torch.bfloat16) or z.ndim < 1 or not z.shape[-1]
            or not w.is_cuda or w.device != z.device or w.dtype != torch.float32 or w.shape != (z.shape[-1],)):
        raise ValueError("RMSNorm expects CUDA FP32/BF16 activations [...,D] and FP32 weights [D] on one device")
    return _Rms.apply(z, w)


class _Film(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, w, film):
        z, film = z.contiguous(), film.contiguous()
        n, s, d = z.shape
        out = torch.empty_like(z)
        r = w.new_empty((n * s,))
        _launch("film", (n*s, 1), 128, z, w, film, out, r, s, d, z.dtype == torch.bfloat16)
        ctx.save_for_backward(z, w, film, r)
        return out

    @staticmethod
    def backward(ctx, dy):
        z, w, film, r = ctx.saved_tensors
        n, s, d = z.shape
        dy = dy.contiguous()
        dz, df, dw = torch.empty_like(z), torch.empty_like(film), w.new_empty((n, d))
        bf = z.dtype == torch.bfloat16
        _launch("film_grad", (n*s, 1), 128, z, w, film, dy, r, dz, s, d, bf)
        _launch("film_params", (n, _blocks(d, 128)), 128, z, w, film, dy, r, df, dw, s, d, bf)
        return dz, dw.sum(0), df


class _Lag(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h0, h1, h2, z, alpha):
        history = tuple(h.contiguous() for h in (h0, h1, h2))
        z = z.contiguous()
        out = torch.empty_like(z)
        ctx.save_for_backward(*history, z, alpha)
        _launch("lag", (_blocks(z.numel()), 1), 256, *history, z, alpha, out, z.numel(),
                z.dtype == torch.bfloat16)
        return out

    @staticmethod
    def backward(ctx, dy):
        *history, z, a = ctx.saved_tensors
        blocks = _blocks(z.numel())
        dh = tuple(torch.empty_like(h) for h in history)
        dz = torch.empty_like(z)
        da = torch.empty(3, blocks, device=z.device, dtype=torch.float32)
        _launch("lag_grad", (blocks, 1), 256, *history, z, a, dy.contiguous(), *dh, dz, da,
                z.numel(), z.dtype == torch.bfloat16)
        return *dh, dz, da.sum(1).to(a.dtype)


class _Homeostasis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, z0, mem, beta, w):
        h, z0, mem = h.contiguous(), z0.contiguous(), mem.contiguous()
        d = h.shape[-1]
        rows = h.numel() // d
        out, r = torch.empty_like(h), w.new_empty((rows,))
        _launch("mz", (rows, 1), 128, h, z0, mem, beta, w, out, r, d, h.dtype == torch.bfloat16)
        ctx.save_for_backward(h, z0, mem, beta, w, r)
        return out

    @staticmethod
    def backward(ctx, dy):
        h, z0, mem, beta, w, r = ctx.saved_tensors
        dy = dy.contiguous()
        rows, d = r.numel(), h.shape[-1]
        dh, dz0, dm = (torch.empty_like(x) for x in (h, z0, mem))
        db, dw = w.new_empty((rows,)), w.new_empty((_blocks(rows, 32), d))
        bf = h.dtype == torch.bfloat16
        _launch("mz_grad", (rows, 1), 128, h, z0, mem, beta, w, r, dy, dh, dz0, dm, db, d, bf)
        _launch("mz_weight", (len(dw), _blocks(d, 128)), 128, h, z0, mem, beta, r, dy, dw, rows, d, bf)
        return dh, dz0, dm, db.sum().reshape_as(beta).to(beta.dtype), dw.sum(0)


# Raw pointers and stream selection must execute on every invocation of a compiled step.
@torch.compiler.disable
def fused_swiglu(packed):
    if (not packed.is_cuda or packed.dtype not in (torch.float32, torch.bfloat16)
            or packed.ndim == 0 or not packed.shape[-1] or packed.shape[-1] % 2):
        raise ValueError("SwiGLU expects a CUDA FP32/BF16 tensor with a positive, even final dimension")
    return _SwiGLU.apply(packed)


@torch.compiler.disable
def fused_rmsnorm_film(z, weight, film):
    if (not z.is_cuda or z.ndim != 3 or z.dtype not in (torch.float32, torch.bfloat16)
            or film.dtype != z.dtype or film.device != z.device or weight.device != z.device
            or weight.dtype != torch.float32 or weight.shape != (z.shape[-1],)
            or film.shape != (len(z), 2 * z.shape[-1]) or not z.shape[-1]):
        raise ValueError("FiLM expects CUDA slots [N,S,D], FP32 weights [D], and matching conditions [N,2D]")
    return _Film.apply(z, weight.contiguous(), film)


def fused_mz_memory(h, z0, z, history, alpha, beta, memory, norm):
    if (z.ndim != 3 or not z.is_cuda or z.dtype not in (torch.float32, torch.bfloat16)
            or len(history) != 3 or alpha.shape != (3,) or beta.numel() != 1
            or beta.device != z.device or beta.dtype != z.dtype or alpha.device != z.device
            or norm.weight.dtype != torch.float32 or norm.weight.device != z.device
            or norm.weight.shape != (z.shape[-1],) or z0.device != z.device or z0.shape != z.shape
            or any(t.shape != z.shape or t.dtype != z.dtype or t.device != z.device for t in (h, *history))):
        raise ValueError("Mori-Zwanzig expects aligned CUDA slot states, three lag weights and one homeostatic gain")
    past = _lag(*history, z, alpha.to(z.dtype).contiguous())
    projected = memory(past)
    if projected.shape != h.shape or projected.device != h.device:
        raise ValueError("Mori-Zwanzig memory projection must preserve slot tensor shape and device")
    return _homeostasis(h, z0.to(h.dtype), projected.to(h.dtype), beta, norm.weight.contiguous())


_lag = torch.compiler.disable(_Lag.apply)
_homeostasis = torch.compiler.disable(_Homeostasis.apply)


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, genes, keep, rows, values, meta, tiles, mask, weights, params, amp, train):
        n, m, b = genes.numel(), params.shape[0], params.shape[-1]
        out = weights.new_zeros((n, m, b))
        present = keep.new_empty((n, m))
        index = rows.new_empty((m, n, 2))
        lengths = rows.new_empty((m,))
        xhat = torch.empty_like(out) if train else None
        r = weights.new_empty((n, m)) if train else None
        _launch("project_index", (m, 1), 256, genes, keep, rows, meta, present, index, lengths, n, rows.shape[1], m)
        _launch("project_bf16" if amp else "project_fp32", (_blocks(n, 16) if amp else n, m), 256,
                index, lengths, values, meta, mask if mask is not None else 0, weights, params, out,
                xhat if train else 0, r if train else 0, n, m, b)
        if train:
            ctx.save_for_backward(index, lengths, xhat, r, params, values, meta, tiles, mask)
            ctx.num_weights = weights.numel()
            ctx.amp = amp
        ctx.mark_non_differentiable(present)
        return out, present

    @staticmethod
    def backward(ctx, dy, _present):
        index, lengths, xhat, r, params, values, meta, tiles, mask = ctx.saved_tensors
        n, m, b = dy.shape
        dy = dy.contiguous()
        dl, dw, dp = torch.empty_like(dy), dy.new_empty((ctx.num_weights,)), torch.empty_like(params)
        _launch("project_grad", (n, m), 128, index, lengths, xhat, r, params, dy, dl, n, m, b, ctx.amp)
        _launch("project_params", (_blocks(b, 32), m), 256, index, lengths, xhat, dy, dl, dp, n, m, b, ctx.amp)
        _launch("project_weight", (len(tiles), 1), 64 if ctx.amp else 256, tiles, index, lengths, values, meta,
                mask if mask is not None else 0, dl, dw, n, m, b, ctx.amp)
        return (None,) * 7 + (dw, dp, None, None)


@torch.compiler.disable
def fused_modality_project(encoder, genes, keep, masked_clade, branch_idx):
    if (genes.ndim != 1 or genes.dtype != torch.long or genes.device != encoder.rows.device
            or keep.shape != (len(encoder.modalities),) or keep.dtype != torch.bool or keep.device != genes.device):
        raise ValueError("Projection expects flat gene IDs and one keep flag per modality on the encoder device")
    mask = None
    if branch_idx is not None and masked_clade in encoder.mask_columns:
        mask = torch.zeros(encoder.total_width, device=genes.device, dtype=torch.bool)
        keep = keep.clone()
        for m, start, width in encoder.mask_columns[masked_clade]:
            hidden = mask.narrow(0, start, width)
            hidden.scatter_(0, branch_idx.long(), True)
            keep[m] &= ~hidden.all()
    weights = torch.cat([m.proj.weight.flatten() for m in encoder.modalities])
    params = torch.stack([p for m in encoder.modalities for p in (m.proj.bias, m.norm.weight, m.embedding)])
    params = params.view(len(encoder.modalities), 3, -1)
    if weights.dtype != torch.float32 or params.dtype != torch.float32:
        raise ValueError("Fused modality projection requires FP32 master parameters")
    train = torch.is_grad_enabled() and (weights.requires_grad or params.requires_grad)
    return _Project.apply(genes.contiguous(), keep.contiguous(), encoder.rows, encoder.values,
                          encoder.table_meta, encoder.weight_tiles, mask, weights, params,
                          torch.is_autocast_enabled("cuda"), train)
