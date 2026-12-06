"""Shared helpers for the layer-1 DSP (stretch, pitch, noise texture, flags).

Ported in part from L2R (GPL-3):
``csharp/samples/UtauEngine_NewGen/Llsm/SpectralInterpolation.cs``,
``Llsm/DeterministicNoise.cs``, ``Audio/Resampling.cs`` (ResampleArray).
This file is distributed under the GPL-3.
"""

import dataclasses

import numpy as np
from nnsvs.llsm import LLSMParams

Arr = np.ndarray | float  # array or scalar operand
VT_FLOOR_DB = -80.0  # L2R VtFloorDb / VtmagnFloorDb
PSD_FLOOR_DB = -120.0


def copy_params(p: LLSMParams) -> LLSMParams:
    """Deep copy of the arrays (the input is never modified)."""
    return dataclasses.replace(
        p,
        **{
            f.name: None if (v := getattr(p, f.name)) is None else np.array(v, copy=True)
            for f in dataclasses.fields(p)
        },
    )


def check_nfft(p: LLSMParams, nfft: int) -> None:
    """Raise if ``vt`` does not have ``nfft // 2 + 1`` bins."""
    if p.vt.shape[1] != nfft // 2 + 1:
        raise ValueError(f'vt has {p.vt.shape[1]} bins, expected nfft // 2 + 1 = {nfft // 2 + 1}')


def faxis(fs: int, nbin: int) -> np.ndarray:
    """Linear 0..fs/2 axis of ``nbin`` points (vt: nfft // 2 + 1, psd: npsd)."""
    return np.linspace(0.0, fs / 2, nbin)


def wrap(x: np.ndarray) -> np.ndarray:
    """Wrap phase to [-pi, pi]."""
    return np.angle(np.exp(1j * x))


def lerp(a: Arr, b: Arr, t: Arr) -> np.ndarray:
    """Linear interpolation."""
    a, b, t = np.asarray(a), np.asarray(b), np.asarray(t)
    return a * (1 - t) + b * t


def circ_lerp(a: Arr, b: Arr, t: Arr) -> np.ndarray:
    """Phase interpolation on the unit circle (SpectralInterpolation.CircularInterpolatePhase)."""
    return np.arctan2(lerp(np.sin(a), np.sin(b), t), lerp(np.cos(a), np.cos(b), t))


def akima(p0: Arr, p1: Arr, p2: Arr, p3: Arr, t: Arr) -> np.ndarray:
    """Uniform 4-point Akima interpolation of [p1, p2] at t in [0, 1] (NaN -> linear)."""
    p0, p1, p2, p3, t = (np.asarray(v, np.float64) for v in (p0, p1, p2, p3, t))
    d0, d1, d2 = p1 - p0, p2 - p1, p3 - p2
    dm1, d3 = 2 * d0 - d1, 2 * d2 - d1

    def slope(wl: np.ndarray, wr: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        w = wl + wr
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(w > 1e-10, (wl * a + wr * b) / np.where(w > 1e-10, w, 1), (a + b) / 2)

    s1 = slope(np.abs(d2 - d1), np.abs(d0 - dm1), d0, d1)
    s2 = slope(np.abs(d3 - d2), np.abs(d1 - d0), d1, d2)
    t2, t3 = t * t, t * t * t
    out = (
        (2 * t3 - 3 * t2 + 1) * p1
        + (t3 - 2 * t2 + t) * s1
        + (-2 * t3 + 3 * t2) * p2
        + (t3 - t2) * s2
    )
    return np.where(np.isfinite(out), out, lerp(p1, p2, t))


def hash_noise(frame: np.ndarray | int, bin_: np.ndarray | int) -> np.ndarray:
    """Deterministic noise in [-0.5, 0.5) from (frame, bin) (DeterministicNoise.Hash)."""
    f = np.asarray(frame, np.int64)
    b = np.asarray(bin_, np.int64)
    m = 0xFFFFFFFF
    h = ((f * 73856093) & m) ^ ((b * 19349663) & m)
    h = (h * 2654435761) & m
    h ^= h >> 16
    h = (h * 0x45D9F3B) & m
    h ^= h >> 16
    return (h & 0xFFFF) / 65536.0 - 0.5


def smooth_value_noise(frames: np.ndarray, nbin: int, interval: int, salt: int = 0) -> np.ndarray:
    """Cosine-blended knot noise (T, nbin) with knots every ``interval`` frames."""
    frames = np.asarray(frames, np.int64)
    knot = frames // interval
    t = (frames % interval) / interval
    blend = ((1 - np.cos(t * np.pi)) / 2)[:, None]
    b = np.arange(nbin)[None, :] + salt
    return hash_noise(knot[:, None], b) * (1 - blend) + hash_noise(knot[:, None] + 1, b) * blend


def frames_of(ms: float, frame_period: float) -> int:
    """L2R constants are given at 5 ms frames; convert a duration to frames (>= 1)."""
    return max(1, round(ms / frame_period))


def resample_axis(x: np.ndarray, ratio: float | np.ndarray) -> np.ndarray:
    """Frequency-axis warp ``y[..., i] = x[..., i / ratio]`` with edge hold (ResampleArray).

    ``ratio > 1`` moves spectral features up. ``ratio`` may be per row, (T,).
    """
    x = np.asarray(x, np.float64)
    n = x.shape[-1]
    r = np.broadcast_to(np.asarray(ratio, np.float64).reshape(-1, 1), (x.shape[0], 1))
    pos = np.clip(np.arange(n)[None, :] / r, 0, n - 1)
    i = np.minimum(np.floor(pos).astype(int), n - 2)
    t = pos - i
    rows = np.arange(x.shape[0])[:, None]
    return x[rows, i] * (1 - t) + x[rows, i + 1] * t
