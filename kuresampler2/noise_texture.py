"""Noise-texture transfer for stretched layer-1 frames ("frozen noise" fix).

Ported from L2R (GPL-3), ``csharp/samples/UtauEngine_NewGen/``:
``Llsm/NoiseTextureTransfer.cs``. This file is distributed under the GPL-3.

The noise model is split into a trend (local mean over +-75 ms of the same
voicing) and a texture (the residual from it). Stretching keeps the trend at the
interpolated position, while the texture is read from a cursor that advances one
source frame per output frame and bounces (palindrome) within +-100 ms of the
stretched position, only on frames whose voicing matches the output frame.

- PSDRES: ``lerp(local mean) + lerp(gain) + shape[tex]`` (shape has linear mean 1).
- PSD (dB), log edc, log eenv depth: the residual at the interpolated position is
  replaced by the residual at the cursor.

Regions with a local stretch <= 1.05 are left untouched (identity).

Unlike L2R, the noise power (PSD + PSDRES) of the transferred frames is finally
matched to the interpolated input over +-75 ms (:func:`match_noise_level`). The
residual clamp and the decorrelation of texture and trend (a loud burst copied to
quiet positions and vice versa) otherwise lower the level: -0.7 dB on average and
down to -5 dB on real vowels.
"""

import numpy as np
from nnsvs.llsm import LLSMParams

from kuresampler2.layer1_utils import copy_params, frames_of, lerp

WINDOW_MS = 100.0
MEAN_RADIUS_MS = 75.0
EDC_CLAMP = 2.0
EDC_FLOOR = 1e-9
PSD_CLAMP = 6.0
PSDRES_CLAMP = 20.0
EENV_CLAMP = 0.7
EENV_DEPTH_LIMIT = 2.5
IDENTITY_STRETCH = 1.05
LEVEL_LIMIT_DB = 12.0


def local_residuals(
    x: np.ndarray, voiced: np.ndarray, radius: int, clamp: float
) -> tuple[np.ndarray, np.ndarray]:
    """Residual from the mean over +-radius frames of the same voicing.

    Args:
        x: (T, D) series; NaN marks missing values.
        voiced: (T,) voicing.
        radius: Half window in frames.
        clamp: Residual clamp.

    Returns:
        (residual (T, D) with 0 where invalid, row validity (T,)).

    """
    t = len(x)
    ok = np.isfinite(x)
    res = np.zeros_like(x, dtype=np.float64)
    if t == 0:
        return res, np.zeros(0, bool)
    lo = np.maximum(np.arange(t) - radius, 0)
    hi = np.minimum(np.arange(t) + radius, t - 1) + 1
    for cls in (False, True):
        rows = voiced == cls
        sel = ok & rows[:, None]
        cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.where(sel, x, 0.0), 0)])
        cn = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(sel, 0)])
        s, c = cs[hi] - cs[lo], cn[hi] - cn[lo]
        good = sel & (c >= 3)
        mean = s / np.maximum(c, 1)
        res = np.where(good, np.clip(x - mean, -clamp, clamp), res)
        ok = np.where(rows[:, None], good, ok)
    valid = ok.any(1)
    return res, valid


class _Cursor:
    """Palindrome texture cursor (NoiseTextureTransfer.NextIndex / AdvanceCursor)."""

    def __init__(self, voiced: np.ndarray, window: int) -> None:
        self.voiced = voiced
        self.window = window
        self.n = len(voiced)
        self.cur = -1
        self.dir = 1

    def next(self, pos: float, out_voiced: bool, stretch: float) -> int | None:
        """Texture source frame, or ``None`` for identity (no transfer)."""
        nearest = int(np.clip(round(pos), 0, self.n - 1))
        if stretch <= IDENTITY_STRETCH:
            self.cur, self.dir = nearest, 1
            return None
        lo = max(0, int(np.floor(pos)) - self.window)
        hi = min(self.n - 1, int(np.ceil(pos)) + self.window)
        if self.cur < 0:
            self.cur, self.dir = nearest, 1
        else:
            self.cur += self.dir
        if self.cur > hi:
            self.cur, self.dir = max(lo, hi - 1), -1
        elif self.cur < lo:
            self.cur, self.dir = min(hi, lo + 1), 1
        if self.voiced[self.cur] == out_voiced:
            return self.cur
        for step in range(1, hi - lo + 1):
            a = self.cur + self.dir * step
            if lo <= a <= hi and self.voiced[a] == out_voiced:
                self.cur = a
                return a
            b = self.cur - self.dir * step
            if lo <= b <= hi and self.voiced[b] == out_voiced:
                self.cur, self.dir = b, -self.dir
                return b
        self.cur = nearest
        return nearest


def _delta(rr: np.ndarray, ok: np.ndarray, tex: int, a: int, b: int, r: float) -> np.ndarray:
    """Residual at the cursor minus the interpolated residual (0 where invalid)."""
    return rr[tex] - lerp(rr[a] * ok[a], rr[b] * ok[b], r)


def _noise_power(p: LLSMParams) -> np.ndarray:
    """Linear noise power per frame, (T,): mean over bins of PSD + PSDRES."""
    db = p.psd if p.psdres is None else p.psd + p.psdres
    return np.mean(10 ** (db / 10), 1)


def match_noise_level(
    ref: LLSMParams, out: LLSMParams, mask: np.ndarray, radius: int
) -> np.ndarray:
    """Make the local noise power of ``out`` equal to that of ``ref`` (in place).

    Args:
        ref: Reference parameters (the interpolated frames).
        out: Parameters to correct (same length); ``psd`` is shifted.
        mask: (T,) frames to correct; the power is summed over these only.
        radius: Half window in frames.

    Returns:
        (T,) applied gain in dB (0 outside ``mask``).

    """
    t = len(mask)
    gain = np.zeros(t)
    if not mask.any():
        return gain
    lo = np.maximum(np.arange(t) - radius, 0)
    hi = np.minimum(np.arange(t) + radius, t - 1) + 1
    cs_ref = np.r_[0.0, np.cumsum(np.where(mask, _noise_power(ref), 0.0))]
    cs_out = np.r_[0.0, np.cumsum(np.where(mask, _noise_power(out), 0.0))]
    with np.errstate(divide='ignore', invalid='ignore'):
        g = 10 * np.log10((cs_ref[hi] - cs_ref[lo]) / (cs_out[hi] - cs_out[lo]))
    gain = np.where(mask & np.isfinite(g), np.clip(g, -LEVEL_LIMIT_DB, LEVEL_LIMIT_DB), 0.0)
    out.psd += gain[:, None]
    return gain


def local_stretch(src_pos: np.ndarray) -> np.ndarray:
    """Output frames per source frame, (T_out,)."""
    pos = np.asarray(src_pos, np.float64)
    if len(pos) < 2:
        return np.ones(len(pos))
    return 1.0 / np.maximum(np.abs(np.gradient(pos)), 1e-6)


def transfer_noise_texture(
    src: LLSMParams,
    out: LLSMParams,
    src_pos: np.ndarray,
    *,
    frame_period: float,
    skip: np.ndarray | None = None,
    stretch: np.ndarray | None = None,
) -> LLSMParams:
    """Put the source noise texture onto stretched frames.

    Args:
        src: Source parameters.
        out: Stretched parameters (``len(src_pos)`` frames), not modified.
        src_pos: (T_out,) fractional source position of each output frame.
        frame_period: Frame period in ms.
        skip: (T_out,) bool, frames left untouched (the cursor still advances).
        stretch: (T_out,) local stretch ratio; estimated from ``src_pos`` if None.

    Returns:
        New parameters.

    """
    res = copy_params(out)
    n = len(src.f0)
    if n == 0 or len(src_pos) == 0:
        return res
    pos = np.clip(np.asarray(src_pos, np.float64), 0, n - 1)
    stretch = local_stretch(pos) if stretch is None else np.asarray(stretch, np.float64)
    skip = np.zeros(len(pos), bool) if skip is None else np.asarray(skip, bool)
    radius = frames_of(MEAN_RADIUS_MS, frame_period)
    voiced = src.f0 > 0

    edc_r, edc_ok = local_residuals(
        np.log(np.maximum(src.edc, EDC_FLOOR)), voiced, radius, EDC_CLAMP
    )
    psd_r, psd_ok = local_residuals(src.psd, voiced, radius, PSD_CLAMP)
    depth = np.abs(src.eenv_ampl).sum(2)
    with np.errstate(divide='ignore'):
        log_depth = np.where((depth > 0) & voiced[:, None], np.log(depth), np.nan)
    eenv_r, eenv_ok = local_residuals(log_depth, voiced, radius, EENV_CLAMP)
    if src.psdres is not None:
        fine, fine_ok = local_residuals(src.psdres, voiced, radius, PSDRES_CLAMP)
        local_mean = src.psdres - fine
        gain = 10 * np.log10(np.mean(10 ** (fine / 10), 1) + 1e-30)
        shape = fine - gain[:, None]
    else:
        local_mean = shape = None
        gain = np.zeros(n)
        fine_ok = np.zeros(n, bool)

    i1 = np.floor(pos).astype(int)
    i2 = np.minimum(i1 + 1, n - 1)
    t = pos - i1
    cursor = _Cursor(voiced, frames_of(WINDOW_MS, frame_period))
    done = np.zeros(len(pos), bool)
    for j in range(len(pos)):
        out_voiced = bool(res.f0[j] > 0)
        tex = cursor.next(float(pos[j]), out_voiced, float(stretch[j]))
        if tex is None or skip[j]:
            continue
        done[j] = True
        a, b, r = i1[j], i2[j], t[j]
        if (
            res.psdres is not None
            and local_mean is not None
            and shape is not None
            and fine_ok[tex]
        ):
            lm_a = local_mean[a] if fine_ok[a] else local_mean[b]
            lm_b = local_mean[b] if fine_ok[b] else lm_a
            g_a = gain[a] if fine_ok[a] else (gain[b] if fine_ok[b] else 0.0)
            g_b = gain[b] if fine_ok[b] else g_a
            if fine_ok[a] or fine_ok[b]:
                res.psdres[j] = lerp(lm_a, lm_b, r) + lerp(g_a, g_b, r) + shape[tex]

        if psd_ok[tex]:
            res.psd[j] += _delta(psd_r, psd_ok, tex, a, b, r)
        if edc_ok[tex]:
            pos_edc = res.edc[j] > 0
            res.edc[j] = np.where(
                pos_edc, res.edc[j] * np.exp(_delta(edc_r, edc_ok, tex, a, b, r)), res.edc[j]
            )
        if out_voiced and eenv_ok[tex]:
            scale = np.exp(_delta(eenv_r, eenv_ok, tex, a, b, r))
            s = np.abs(res.eenv_ampl[j]).sum(1)
            lim = (res.edc[j] > 0) & (s > 0)
            scale = np.where(
                lim, np.minimum(scale, EENV_DEPTH_LIMIT * res.edc[j] / np.where(lim, s, 1)), scale
            )
            res.eenv_ampl[j] *= scale[:, None]
    match_noise_level(out, res, done, radius)
    return res
