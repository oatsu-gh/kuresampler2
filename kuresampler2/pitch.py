"""Pitch shift of layer-1 parameters.

Ported from L2R (GPL-3), ``csharp/samples/UtauEngine_NewGen/``:
``Synthesis/StandardSynthesizer.cs`` (lines 183-295, per-frame pitch shift) and
``Llsm/FrameInterpolatorNm.cs`` (ExtendVsphseForPitchShift). This file is
distributed under the GPL-3.

- f0 is replaced on frames voiced in both the source and ``f0_new``. Frames with
  ``f0_new <= 0`` become unvoiced; unvoiced source frames stay unvoiced.
- vt gets ``-20 log10(f0_new / f0)`` (ratio clipped to [1/4, 4]): with a fixed vt,
  the layer-1 harmonic level rises 6 dB/oct, so this keeps the level pitch-neutral.
- nhar follows ``min(MAXNHAR, fs / 2 / f0_new)``. When it grows, psi is extended
  with the LF phase of Rd (``nnsvs.llsm.lf_phase``, in place of L2R's native
  ``llsm_compute_vsphse_from_rd``) matched to the measured phase by a least-squares
  offset + slope on the last 8 harmonics; a linear extrapolation is the fallback.

Not ported: PhaseConsistentF0 (needs the layer-0 H1 phase; layer-1 psi is RPS),
HarmonicDeviation (d flag) and MicroProsody (J flag).
"""

import numpy as np
from nnsvs.llsm import MAXNHAR, LLSMParams, lf_phase

from kuresampler2.layer1_utils import VT_FLOOR_DB, check_nfft, copy_params, wrap

MAX_RATIO = 4.0
N_FIT = 8
MIN_NHAR_EXTEND = 4


def _fit_offset_slope(
    meas: np.ndarray, model: np.ndarray, k: np.ndarray
) -> tuple[float, float] | None:
    """Least squares ``unwrap(meas - model) ~ a + b k``; None if ill-posed."""
    d = np.unwrap(meas - model)
    if not np.all(np.isfinite(d)) or len(k) < 2:
        return None
    b, a = np.polyfit(k.astype(np.float64), d, 1)
    if not (np.isfinite(a) and np.isfinite(b)):
        return None
    return float(a), float(b)


def extend_phase(psi: np.ndarray, n_old: int, n_new: int, f0: float, rd: float) -> np.ndarray:
    """Extend one frame of psi from ``n_old`` to ``n_new`` harmonics, (n_new,)."""
    out = np.zeros(n_new)
    out[:n_old] = psi[:n_old]
    k = np.arange(n_new)
    model = lf_phase(np.array([f0]), np.array([rd]), np.array([n_new]), n_new)[0]
    start = n_old - min(N_FIT, n_old)
    fit = _fit_offset_slope(psi[start:n_old], model[start:n_old], k[start:n_old])
    if fit is not None:
        a, b = fit
        out[n_old:] = wrap(model[n_old:] + a + b * k[n_old:])
    else:
        d = wrap(np.diff(psi[n_old - 3 : n_old])).mean()
        out[n_old:] = wrap(psi[n_old - 1] + d * (k[n_old:] - n_old + 1))
    return out


def shift_pitch(
    params: LLSMParams,
    f0_new: np.ndarray,
    *,
    fs: int,
    nfft: int,
    compensate: bool = True,
    extend: bool = True,
) -> LLSMParams:
    """Set a new f0 contour on layer-1 parameters.

    Args:
        params: Layer-1 parameters (not modified).
        f0_new: (T,) target f0 in Hz (<= 0 for unvoiced).
        fs: Sampling rate.
        nfft: FFT size of ``vt``.
        compensate: Apply the ``-20 log10(ratio)`` vt compensation.
        extend: Extend psi when nhar grows (L2R ``N1`` disables it).

    Returns:
        New parameters.

    """
    check_nfft(params, nfft)
    f0_new = np.asarray(f0_new, np.float64).reshape(-1)
    if len(f0_new) != len(params.f0):
        raise ValueError(f'f0_new has {len(f0_new)} frames, expected {len(params.f0)}')
    p = copy_params(params)
    voiced = (params.f0 > 0) & (f0_new > 0)
    p.f0 = np.where(voiced, f0_new, 0.0)
    if compensate and voiced.any():
        ratio = np.clip(f0_new[voiced] / params.f0[voiced], 1 / MAX_RATIO, MAX_RATIO)
        vt = params.vt[voiced]
        # the floor never raises a bin above its original value
        p.vt[voiced] = np.maximum(vt - 20 * np.log10(ratio)[:, None], np.minimum(vt, VT_FLOOR_DB))

    target = np.where(
        voiced, np.minimum(MAXNHAR, np.floor(fs / 2 / np.maximum(p.f0, 1e-6))), 0
    ).astype(int)
    old = np.minimum(params.nhar, params.psi.shape[1])
    grow = voiced & (target > old) & (old >= MIN_NHAR_EXTEND)
    nhar = np.where(grow & extend, target, np.minimum(target, old))
    width = max(params.psi.shape[1], int(nhar.max(initial=0)))
    psi = np.zeros((len(p.f0), width))
    psi[:, : params.psi.shape[1]] = params.psi
    if extend:
        for i in np.where(grow)[0]:
            psi[i, : target[i]] = extend_phase(
                params.psi[i], int(old[i]), int(target[i]), p.f0[i], params.rd[i]
            )
    psi[np.arange(width)[None, :] >= nhar[:, None]] = 0.0
    p.psi, p.nhar = psi, nhar
    return p
