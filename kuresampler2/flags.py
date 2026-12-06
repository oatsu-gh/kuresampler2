"""UTAU flags applied to layer-1 parameters.

Ported in part from L2R (GPL-3), ``csharp/samples/UtauEngine_NewGen/``:
``Effects/BreathinessEffect.cs``, ``GenderEffect.cs``, ``FormantFollowEffect.cs``,
``HnrEffect.cs``, ``SpectralTiltEffect.cs``, ``SpectralUtils.cs`` and
``Cli/FlagSet.cs``. This file is distributed under the GPL-3.

``flags`` is a ``{name: int | None}`` dict as parsed by the upstream hifisampler
(``Resampler.flags``); ``None`` (flag without a value) means the default.

| flag | range (default)    | origin      | layer-1 effect                                               |
| ---- | ------------------ | ----------- | ------------------------------------------------------------ |
| Hb   | 0..500 (100)       | hifisampler | noise gain ``20 log10(Hb / 100)`` dB on psd                  |
| Hv   | 0..150 (100)       | hifisampler | harmonic gain ``20 log10(Hv / 100)`` dB on vt (voiced)       |
| Ht   | -100..100 (0)      | hifisampler | tension: ``Rd * 2 ** (-Ht / 100)`` (H1 level is kept by LF)  |
| Hr   | -100..100 (0)      | hifisampler | singer's formant: +-6 dB Gaussian bump at 3 kHz on vt        |
| g    | -100..100 (0)      | hifisampler | formant shift ``2 ** (-g / 200)`` (= hifisampler key shift   |
|      |                    |             | ``-0.06 g`` semitones) on vt and psd; g > 0 lowers formants  |
| B    | 0..100 (50)        | L2R         | breathiness (vt attenuation, psd gain with formant coupling, |
|      |                    |             | air shelf, organic texture, eenv jitter)                     |
| F    | 0..100 (100)       | L2R         | formant follow on vt: ``1 + (pitch_ratio - 1) F / 100``;     |
|      |                    |             | F100 follows the pitch, F0 keeps the llsm envelope (needs    |
|      |                    |             | ``pitch_ratio``; the direction is inverted from L2R)         |
| T    | -12..12 (0)        | L2R         | spectral tilt dB/oct on vt, formant peaks kept               |
| D    | 0..100 (0)         | L2R         | HNR enhancement: SNR-adaptive psd reduction (<= 6 dB)        |

Handled elsewhere (not layer 1): ``t`` (pitch), ``A``, ``P``, ``HG``, ``G``, ``He``,
``e`` / ``l`` (timing / post-processing). Not supported: ``Ho`` (openness), L2R
``U``, ``K``, ``Q``, ``Y``, ``J`` and the bool flags. ``F`` and ``T`` are not in
the upstream flag regex; use :func:`parse_extra_flags`.
"""

import re
from collections.abc import Mapping

import numpy as np
from nnsvs.llsm import RD_RANGE, LLSMParams, source_lip_db

from kuresampler2.layer1_utils import (
    PSD_FLOOR_DB,
    VT_FLOOR_DB,
    check_nfft,
    copy_params,
    faxis,
    hash_noise,
    resample_axis,
    smooth_value_noise,
)

# name: (default, lo, hi)
FLAG_RANGES: dict[str, tuple[int, int, int]] = {
    'Hb': (100, 0, 500),
    'Hv': (100, 0, 150),
    'Ht': (0, -100, 100),
    'Hr': (0, -100, 100),
    'g': (0, -100, 100),
    'B': (50, 0, 100),
    'F': (100, 0, 100),
    'T': (0, -12, 12),
    'D': (0, 0, 100),
}
# L2R Cli/FlagSet.cs; no upstream flag name contains 'F' or 'T'
EXTRA_FLAG_RE = {'F': re.compile(r'F(\d+)'), 'T': re.compile(r'T([+-]?\d+)')}
MIN_GAIN = 1e-5  # -100 dB for Hb0 / Hv0
HR_FREQ, HR_BW, HR_DB = 3000.0, 600.0, 6.0
MAX_TILT_DB = 18.0
PSD_PHYS_SCALE = 2.0 / 44100.0  # layer0.c PSD convention (HnrEffect)


def parse_extra_flags(flags: str) -> dict[str, int]:
    """Parse ``F`` and ``T`` (not in the upstream ``flag_re``) from a UTAU flag string."""
    s = flags.replace('/', '')
    return {k: int(m.group(1)) for k, r in EXTRA_FLAG_RE.items() if (m := r.search(s))}


def flag_value(flags: Mapping[str, int | None], name: str) -> int:
    """Clipped flag value (default when missing or None)."""
    default, lo, hi = FLAG_RANGES[name]
    v = flags.get(name)
    return default if v is None else int(np.clip(v, lo, hi))


def apply_flags(
    params: LLSMParams,
    flags: Mapping[str, int | None],
    *,
    fs: int,
    nfft: int,
    pitch_ratio: np.ndarray | float | None = None,
) -> LLSMParams:
    """Apply the layer-1 flags (see the module docstring).

    Args:
        params: Layer-1 parameters (not modified).
        flags: Parsed flags; unknown names are ignored.
        fs: Sampling rate.
        nfft: FFT size of ``vt``.
        pitch_ratio: (T,) or scalar new f0 / source f0, used by ``F`` (None skips ``F``).

    Returns:
        New parameters.

    """
    check_nfft(params, nfft)
    p = copy_params(params)
    v = p.f0 > 0
    fv, fp = faxis(fs, p.vt.shape[1]), faxis(fs, p.psd.shape[1])

    if (b := flag_value(flags, 'B')) != 50:
        _breathiness(p, (b - 50) / 50)
    if (hb := flag_value(flags, 'Hb')) != 100:
        p.psd = np.maximum(PSD_FLOOR_DB, p.psd + 20 * np.log10(max(hb / 100, MIN_GAIN)))
    if (hv := flag_value(flags, 'Hv')) != 100:
        p.vt[v] += 20 * np.log10(max(hv / 100, MIN_GAIN))
    if (ht := flag_value(flags, 'Ht')) != 0:
        p.rd[v] = np.clip(p.rd[v] * 2 ** (-ht / 100), *RD_RANGE)
    if (hr := flag_value(flags, 'Hr')) != 0:
        p.vt[v] += hr / 100 * HR_DB * np.exp(-0.5 * ((fv - HR_FREQ) / HR_BW) ** 2)
    if (g := flag_value(flags, 'g')) != 0:
        r = 2 ** (-g / 200)
        p.vt[v] = resample_axis(p.vt[v], r)
        p.psd = resample_axis(p.psd, r)
    if (f := flag_value(flags, 'F')) != 0 and pitch_ratio is not None:
        pr = np.broadcast_to(np.asarray(pitch_ratio, np.float64), p.f0.shape)
        shift = 1 + (pr - 1) * f / 100
        rows = v & (np.abs(pr - 1) >= 0.05)
        p.vt[rows] = resample_axis(p.vt[rows], shift[rows])
    if (tilt := flag_value(flags, 'T')) != 0:
        _spectral_tilt(p, tilt, fs)
    if (d := flag_value(flags, 'D')) != 0:
        _hnr(p, d, fs, fv, fp)
    return p


def _breathiness(p: LLSMParams, ratio: float) -> None:
    """BreathinessEffect (``ratio`` = (B - 50) / 50, frame index = output index)."""
    voice_att = ratio * (6.0 if ratio < 0 else 30.0)
    noise_gain = ratio * (6.0 if ratio < 0 else 12.0)
    npsd = p.psd.shape[1]
    fr = np.arange(npsd) / max(1, npsd - 1)
    psd = p.psd + noise_gain * (1 + 0.5 * fr)
    if ratio > 0 and npsd > 1:
        vt_on_psd = resample_bins(p.vt, npsd)
        valid = p.vt > VT_FLOOR_DB + 1
        cnt = valid.sum(1, keepdims=True)
        mean = np.where(
            cnt > 0, np.where(valid, p.vt, 0).sum(1, keepdims=True) / np.maximum(cnt, 1), 0
        )
        dev = np.clip(vt_on_psd - mean, -18, 18)
        psd += dev * (0.15 + 0.20 * fr) * ratio
        psd += np.where(fr > 0.75, (fr - 0.75) / 0.25 * 4 * ratio, 0)
    psd = np.maximum(PSD_FLOOR_DB, psd)
    p.vt[:] = np.maximum(VT_FLOOR_DB, p.vt - voice_att)
    if ratio > 0:
        psd = np.maximum(PSD_FLOOR_DB, psd + _organic_texture(len(p.f0), npsd, ratio))
    p.psd = psd
    p.edc = np.maximum(0.0, p.edc * 10 ** (noise_gain / 20))
    if ratio > 0:
        frames = np.arange(len(p.f0))
        ch = np.arange(p.eenv_ampl.shape[1])
        jitter = hash_noise(frames[:, None], 5000 + ch[None, :]) * 2
        p.eenv_ampl *= np.clip(1 + jitter * 0.15 * ratio, 0.5, 1.6)[:, :, None]


def resample_bins(x: np.ndarray, n: int) -> np.ndarray:
    """Linear resampling of the last axis (0..fs/2) to ``n`` points."""
    src = np.linspace(0, 1, x.shape[1])
    dst = np.linspace(0, 1, n)
    return np.stack([np.interp(dst, src, row) for row in x]) if len(x) else np.zeros((0, n))


def _organic_texture(t: int, npsd: int, strength: float) -> np.ndarray:
    """ApplyOrganicBreathTexture: slow AM, 4-band flutter and bursts, (T, npsd) dB."""
    frames = np.arange(t)
    glob = smooth_value_noise(frames, 1, 10, salt=7777)[:, 0] * 2.5 * strength
    bands = smooth_value_noise(frames, 4, 4, salt=8000) * 1.8 * strength
    bt = (frames % 15) / 15
    base = hash_noise(frames // 15, 9999) + 0.5
    burst = np.where(base > 0.6, np.sin(bt * np.pi) * (base - 0.6) / 0.4 * 3.5 * strength, 0.0)
    fr = np.arange(npsd) / max(1, npsd - 1)
    band = np.minimum((fr * 4).astype(int), 3)
    mod = (glob[:, None] + bands[:, band]) * (0.4 + fr * 1.2)
    mod += np.where(fr > 0.25, burst[:, None] * np.minimum(1, (fr - 0.25) * 4), 0)
    return mod


def _formant_peaks(vt: np.ndarray, fs: int) -> np.ndarray:
    """Up to 5 local maxima above -40 dB in 200..5000 Hz (SpectralUtils)."""
    n = len(vt)
    lo = max(1, int(200 / (fs / 2) * n))
    hi = min(n - 2, int(5000 / (fs / 2) * n))
    i = np.arange(lo, hi + 1)
    pk = i[(vt[i] > -40) & (vt[i] > vt[i - 1]) & (vt[i] > vt[i + 1])]
    return pk[np.argsort(-vt[pk])[:5]] if len(pk) > 5 else pk


def _spectral_tilt(p: LLSMParams, tilt: int, fs: int) -> None:
    """SpectralTiltEffect on voiced frames."""
    n = p.vt.shape[1]
    fk = np.arange(n) / max(1, n - 1) * fs / 2000
    gain = np.clip(tilt * np.log2(np.maximum(fk, 0.1)), -MAX_TILT_DB, MAX_TILT_DB)
    bw = max(3, n // 100)
    k = np.arange(-bw, bw + 1)
    w = np.exp(-(k**2) / (2 * (bw / 2) ** 2))
    for i in np.where(p.f0 > 0)[0]:
        orig = p.vt[i].copy()
        vt = orig + gain
        for pk in _formant_peaks(orig, fs):
            corr = (orig[pk] - vt[pk]) * (0.5 if tilt < 0 else 0.7)
            j = pk + k
            ok = (j >= 0) & (j < n)
            vt[j[ok]] += corr * w[ok]
        p.vt[i] = np.maximum(vt, VT_FLOOR_DB)


def _hnr(p: LLSMParams, strength: int, fs: int, fv: np.ndarray, fp: np.ndarray) -> None:
    """HnrEffect: reduce psd by up to 6 dB where the harmonic-to-noise ratio is low."""
    voiced = np.where((p.f0 > 0) & (p.nhar > 0))[0]
    if len(voiced) == 0:
        return
    max_red = 6.0 * strength / 100
    src = source_lip_db(p.f0[voiced], p.rd[voiced], fs)
    fsrc = np.linspace(0, fs / 2, src.shape[1])
    df = fs / 2 / max(1, len(fp) - 1)
    npsd = p.psd.shape[1]
    weight = 0.3 + 0.7 * np.arange(npsd) / max(1, npsd - 1)
    for row, i in enumerate(voiced):
        fk = p.f0[i] * np.arange(1, p.nhar[i] + 1)
        h_db = np.interp(fk, fv, p.vt[i]) + np.interp(fk, fsrc, src[row])
        harm = np.sum(10 ** (h_db / 10) / 2)
        noise = np.sum(10 ** (p.psd[i] / 10) * PSD_PHYS_SCALE * df)
        if harm <= 1e-20:
            continue
        snr = 10 * np.log10(harm / max(noise, 1e-20))
        factor = float(np.clip(1 - (snr - 10) / 20, 0, 1))
        if factor > 0.01:
            p.psd[i] -= max_red * factor * weight
