"""Layer-1 frame interpolation for time stretching.

Ported from L2R (GPL-3), ``csharp/samples/UtauEngine_NewGen/``:
``Llsm/FrameInterpolator.cs``, ``Llsm/FrameInterpolatorNm.cs``,
``Llsm/SpectralInterpolation.cs``, ``Llsm/TransientDetector.cs``,
``Llsm/VsphseSmoother.cs`` and ``Synthesis/StandardSynthesizer.cs``
(InterpolateFrameAt). This file is distributed under the GPL-3.

Per output frame at the fractional source position ``src_pos``:

- Near-integer positions (fraction < 0.01 or > 0.99) copy the nearest frame.
- Otherwise ``[i1, i2]`` is interpolated, with 4-point Akima when ``i1 - 1`` and
  ``i2 + 1`` exist (else linear):
  - f0: Akima if all 4 frames are voiced, linear if i1 and i2 are voiced.
  - Rd: Akima / linear on log Rd.
  - vt (dB): Akima / linear per bin. At V/UV transitions the voiced frame is used
    with an equal-power cosine fade (>= -24 dB).
  - psi: circular interpolation, Akima on the unwrapped phase when all 4 frames
    carry the harmonic.
  - noise (psd, edc, eenv): always interpolated (eenv phase circularly), with a
    smooth +-0.5 dB value noise on the PSD. PSDRES is taken from the base frame.
- Transient source frames (spectral flux > mean + 2 sigma) keep vt of the nearest
  frame (the L2R default "copy vt only" mode).

Differences from L2R: Akima on vt / f0 needs all 4 frames voiced (L2R: i1, i2),
nhar is capped by fs / 2 / f0, and the f0 upper clip scales with the input.
"""

import numpy as np
from nnsvs.llsm import RD_RANGE, LLSMParams

from kuresampler2.layer1_utils import (
    VT_FLOOR_DB,
    akima,
    check_nfft,
    circ_lerp,
    copy_params,
    frames_of,
    lerp,
    smooth_value_noise,
    wrap,
)

COPY_EPS = 0.01  # L2R: ratio < 0.01 or > 0.99 copies the frame
MIN_F0 = 50.0
FADE_FLOOR_DB = -24.0
PSD_VARIATION_DB = 0.5
PSD_VARIATION_MS = 40.0  # knot interval (8 frames at 5 ms)
PHASE_JITTER = 0.15  # rad, VsphseSmoother
MAGN_JITTER = 1.0  # dB, VsphseSmoother


def fade_db(progress: np.ndarray) -> np.ndarray:
    """Equal-power cosine fade in dB (0 -> -24 dB, 1 -> 0 dB)."""
    fade = 0.5 * (1 - np.cos(np.pi * progress))
    return np.maximum(FADE_FLOOR_DB, 10 * np.log10(np.maximum(1e-8, fade)))


def detect_transients(vt: np.ndarray) -> np.ndarray:
    """Positive spectral flux of vt above mean + 2 sigma, (T,) bool."""
    flux = np.zeros(len(vt))
    if len(vt) < 2:
        return flux > 0
    flux[1:] = np.maximum(np.diff(vt, axis=0), 0).sum(1)
    return flux > flux.mean() + 2 * flux.std()


def _voiced_runs_window(voiced: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Window [lo, hi] around each frame clamped to its voiced run."""
    n = len(voiced)
    run = np.cumsum(np.r_[True, voiced[1:] != voiced[:-1]])
    idx = np.arange(n)
    lo, hi = np.maximum(idx - radius, 0), np.minimum(idx + radius, n - 1)
    while True:
        bad = run[lo] != run
        if not bad.any():
            break
        lo[bad] += 1
    while True:
        bad = run[hi] != run
        if not bad.any():
            break
        hi[bad] -= 1
    return lo, hi


def smooth_layer1(params: LLSMParams, radius: int = 2) -> LLSMParams:
    """Remove analysis jitter of psi and vt inside voiced runs (VsphseSmoother).

    Corrections larger than the jitter thresholds are treated as real changes and
    the original value is kept.
    """
    p = copy_params(params)
    voiced = params.f0 > 0
    lo, hi = _voiced_runs_window(voiced, radius)
    w = params.psi.shape[1]
    for i in np.where(voiced & (hi - lo >= 2))[0]:
        sl = slice(lo[i], hi[i] + 1)
        n = params.nhar[i]
        valid = np.arange(w)[None, :] < params.nhar[sl, None]
        z = np.where(valid, np.exp(1j * params.psi[sl]), 0).sum(0)[:n]
        cur = params.psi[i, :n]
        avg = np.angle(z)
        keep = (np.abs(z) ** 2 <= 0.25) | (np.abs(wrap(avg - cur)) > PHASE_JITTER)
        p.psi[i, :n] = np.where(keep, cur, avg)
        avg_vt = params.vt[sl].mean(0)
        cur_vt = params.vt[i]
        p.vt[i] = np.where(np.abs(avg_vt - cur_vt) <= MAGN_JITTER, avg_vt, cur_vt)
    return p


def _interp_phase(
    psi: np.ndarray,
    nhar: np.ndarray,
    idx: tuple[np.ndarray, ...],
    t: np.ndarray,
    cubic: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Psi / nhar of frames where i1 and i2 are both voiced (InterpVsphse4)."""
    w = psi.shape[1]
    k = np.arange(w)[None, :]
    n0, n1, n2, n3 = (nhar[i][:, None] for i in idx)
    p0, p1, p2, p3 = (psi[i] for i in idx)
    tt = t[:, None]
    out = circ_lerp(p1, p2, tt)
    # Akima on the unwrapped phase where all 4 frames carry the harmonic
    u1 = p0 + wrap(p1 - p0)
    u2 = u1 + wrap(p2 - u1)
    u3 = u2 + wrap(p3 - u2)
    ak = wrap(akima(p0, u1, u2, u3, tt))
    use_ak = cubic[:, None] & (k < np.minimum(np.minimum(n0, n1), np.minimum(n2, n3)))
    out = np.where(use_ak, ak, out)
    # Harmonics only one frame carries are taken from it (frame 2 first)
    out = np.where(k >= n1, p2, out)
    out = np.where((k >= n2) & (k < n1), p1, out)
    nh = np.maximum(n1, n2)[:, 0]
    out[k >= nh[:, None]] = 0.0
    return out, nh


def stretch_frames(
    params: LLSMParams,
    src_pos: np.ndarray,
    *,
    fs: int,
    frame_period: float,
    nfft: int,
    protect: np.ndarray | None = None,
    transient: bool = True,
    smooth: bool = False,
    noise_texture: bool = False,
    psd_variation_db: float = PSD_VARIATION_DB,
) -> LLSMParams:
    """Resample layer-1 frames at fractional source positions.

    Args:
        params: Source layer-1 parameters (not modified).
        src_pos: (T_out,) fractional source frame position of each output frame.
        fs: Sampling rate.
        frame_period: Frame period in ms.
        nfft: FFT size of ``vt`` (``vt.shape[1] == nfft // 2 + 1``).
        protect: (T_out,) bool, output frames where transient protection applies
            (L2R: the consonant part). ``None`` applies it everywhere.
        transient: Keep vt of the nearest frame at transient source frames.
        smooth: Apply :func:`smooth_layer1` to the source first (L2R ``s`` flag).
        noise_texture: Transfer the noise texture in stretched parts
            (:func:`kuresampler2.noise_texture.transfer_noise_texture`, L2R ``t``).
        psd_variation_db: Amplitude of the smooth PSD value noise on interpolated
            frames (0 disables it).

    Returns:
        New parameters with ``len(src_pos)`` frames.

    """
    check_nfft(params, nfft)
    src = smooth_layer1(params) if smooth else params
    n = len(src.f0)
    pos = np.clip(np.asarray(src_pos, np.float64).reshape(-1), 0, n - 1)
    i1 = np.floor(pos).astype(int)
    t = pos - i1
    i2 = np.minimum(i1 + 1, n - 1)
    nearest = np.where(t < 0.5, i1, i2)
    interp = (i1 != i2) & (t >= COPY_EPS) & (t <= 1 - COPY_EPS)
    cubic = (i1 > 0) & (i2 < n - 1)
    i0, i3 = np.maximum(i1 - 1, 0), np.minimum(i2 + 1, n - 1)
    v0, v1, v2, v3 = (src.f0[i] > 0 for i in (i0, i1, i2, i3))
    both = v1 & v2
    all4 = cubic & v0 & both & v3
    # base frame: the voiced one at V/UV transitions, else the nearest
    base = np.where(interp & v1 & ~v2, i1, np.where(interp & ~v1 & v2, i2, nearest))
    out = _take(src, base)

    m = np.where(interp)[0]
    if len(m) > 0:
        idx = (i0[m], i1[m], i2[m], i3[m])
        _interp_frames(out, src, m, idx, t[m], cubic[m], both[m], all4[m], (v1[m], v2[m]))
        if psd_variation_db > 0:
            interval = frames_of(PSD_VARIATION_MS, frame_period)
            noise = smooth_value_noise(m, out.psd.shape[1], interval)
            out.psd[m] += noise * psd_variation_db
        nh_cap = np.floor(fs / 2 / np.maximum(out.f0[m], 1.0)).astype(int)
        out.nhar[m] = np.where(out.f0[m] > 0, np.minimum(out.nhar[m], nh_cap), 0)
        out.psi[m] = np.where(
            np.arange(out.psi.shape[1])[None, :] < out.nhar[m, None], out.psi[m], 0.0
        )

    is_tr = np.zeros(len(pos), bool)
    if transient and n > 1:
        tr = detect_transients(src.vt)
        is_tr = interp & (tr[i1] | tr[i2])
        if protect is not None:
            is_tr &= np.asarray(protect, bool)
        out.vt[is_tr] = src.vt[nearest[is_tr]]

    if noise_texture:
        from kuresampler2.noise_texture import transfer_noise_texture

        out = transfer_noise_texture(src, out, pos, frame_period=frame_period, skip=is_tr)
    return out


def _take(p: LLSMParams, idx: np.ndarray) -> LLSMParams:
    return LLSMParams(
        f0=p.f0[idx],
        rd=p.rd[idx],
        vt=p.vt[idx],
        psi=p.psi[idx],
        nhar=p.nhar[idx],
        psd=p.psd[idx],
        psdres=None if p.psdres is None else p.psdres[idx],
        edc=p.edc[idx],
        eenv_ampl=p.eenv_ampl[idx],
        eenv_phse=p.eenv_phse[idx],
    )


def _interp_frames(
    out: LLSMParams,
    src: LLSMParams,
    m: np.ndarray,
    idx: tuple[np.ndarray, ...],
    t: np.ndarray,
    cubic: np.ndarray,
    both: np.ndarray,
    all4: np.ndarray,
    voicing: tuple[np.ndarray, np.ndarray],
) -> None:
    """Fill the interpolated output frames ``m`` in place (Interpolate2 / 4)."""
    i0, i1, i2, i3 = idx
    v1, v2 = voicing
    tt = t[:, None]

    def ip(x: np.ndarray, use_ak: np.ndarray) -> np.ndarray:
        """Akima where ``use_ak`` else linear, along axis 0 of the gathered frames."""
        a, b = x[i1], x[i2]
        shape = (-1,) + (1,) * (a.ndim - 1)
        tr = t.reshape(shape)
        return np.where(use_ak.reshape(shape), akima(x[i0], a, b, x[i3], tr), lerp(a, b, tr))

    # f0
    f0 = src.f0
    hi = np.maximum(800.0, 1.5 * np.maximum.reduce([f0[i] for i in idx]))
    f0_ak = np.clip(akima(f0[i0], f0[i1], f0[i2], f0[i3], t), MIN_F0, hi)
    f0_lin = np.maximum(MIN_F0, lerp(f0[i1], f0[i2], t))
    out.f0[m] = np.where(
        all4, f0_ak, np.where(both, f0_lin, np.where(v2, f0[i2], np.where(v1, f0[i1], 0.0)))
    )

    # Rd on log scale (V/UV: the voiced frame's Rd)
    log_rd = np.log(np.clip(src.rd, *RD_RANGE))
    rd = np.exp(np.clip(ip(log_rd, cubic), *np.log(RD_RANGE)))
    vuv = v1 ^ v2
    out.rd[m] = np.where(vuv, np.where(v1, src.rd[i1], src.rd[i2]), rd)

    # vt (dB)
    vt = np.where(both[:, None], ip(src.vt, all4), lerp(src.vt[i1], src.vt[i2], tt))
    progress = np.where(v2, t, 1 - t)
    vt_fade = src.vt[np.where(v1, i1, i2)] + fade_db(progress)[:, None]
    out.vt[m] = np.maximum(VT_FLOOR_DB, np.where(vuv[:, None], vt_fade, vt))

    # psi / nhar (both voiced; otherwise the base frame's)
    b = np.where(both)[0]
    if len(b) > 0:
        psi, nh = _interp_phase(src.psi, src.nhar, tuple(i[b] for i in idx), t[b], cubic[b])
        out.psi[m[b]] = psi
        out.nhar[m[b]] = nh

    # noise model: always interpolated
    out.psd[m] = ip(src.psd, cubic)
    out.edc[m] = np.maximum(0.0, ip(src.edc, cubic))
    out.eenv_ampl[m] = np.maximum(0.0, ip(src.eenv_ampl, cubic))
    out.eenv_phse[m] = circ_lerp(src.eenv_phse[i1], src.eenv_phse[i2], t[:, None, None])


__all__ = ['copy_params', 'detect_transients', 'smooth_layer1', 'stretch_frames']
