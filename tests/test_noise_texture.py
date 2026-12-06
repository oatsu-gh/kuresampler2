"""Tests for kuresampler2.noise_texture (noise texture transfer)."""

import dataclasses

import numpy as np
import pytest
from scipy.signal import lfilter

pytest.importorskip('pyllsm2')
from kuresampler2.noise_texture import local_residuals, transfer_noise_texture
from kuresampler2.stretch import stretch_frames

from nnsvs import llsm

FS, FP, NFFT = 24000, 5.0, 2048
HOP = int(FS * FP / 1000)


def _vowel(fs: int = FS, dur: float = 0.6, f0: float = 220.0) -> tuple[np.ndarray, np.ndarray]:
    """Unvoiced noise (0.1 s) + vowel with vibrato, and the frame f0."""
    rng = np.random.default_rng(0)
    t = np.arange(int(dur * fs)) / fs
    ph = 2 * np.pi * np.cumsum(f0 * (1 + 0.01 * np.sin(2 * np.pi * 5 * t))) / fs
    x = sum(np.sin(k * ph) / k for k in range(1, int(0.45 * fs / f0)))
    for fc, bw in ((700, 80), (1200, 90), (2600, 120)):
        r = np.exp(-np.pi * bw / fs)
        x = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * fc / fs), r * r], x)
    x = 0.3 * x / np.abs(x).max() + 0.003 * rng.standard_normal(len(t))
    x[: int(0.1 * fs)] = 0.02 * rng.standard_normal(int(0.1 * fs))
    f0s = np.full(len(t) // HOP, f0)
    f0s[: int(0.1 * fs) // HOP] = 0
    return x, f0s


@pytest.fixture(scope='module')
def params() -> llsm.LLSMParams:
    """Analyzed layer-1 parameters of the synthetic vowel."""
    return llsm.analyze(*_vowel(), FS, FP)


def _db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12))


def _same(a: llsm.LLSMParams, b: llsm.LLSMParams) -> bool:
    return all(
        np.array_equal(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a)
    )


def _power_db(level_db: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(10 ** (level_db / 10))))


def test_local_residuals() -> None:
    """Local residuals."""
    x = np.arange(10.0)[:, None] * np.ones((1, 2))
    res, ok = local_residuals(x, np.ones(10, bool), 2, 100.0)
    assert ok.all()
    np.testing.assert_allclose(res[2:-2], 0)
    res, ok = local_residuals(x, np.r_[np.ones(2, bool), np.zeros(8, bool)], 2, 100.0)
    assert not ok[:2].any() and ok[2:].all()  # < 3 neighbours of the same voicing


def test_texture_keeps_level(params: llsm.LLSMParams) -> None:
    """Texture transfer keeps the PSD power, even with loud frames beyond PSD_CLAMP."""
    p = dataclasses.replace(params, psd=params.psd.copy())
    p.psd[::12] += 15.0
    n = len(p.f0)
    pos = np.linspace(0, n - 1, 3 * n)
    plain = stretch_frames(p, pos, fs=FS, frame_period=FP, nfft=NFFT)
    tex = transfer_noise_texture(p, plain, pos, frame_period=FP)

    def level(q: llsm.LLSMParams) -> np.ndarray:
        db = q.psd if q.psdres is None else q.psd + q.psdres
        return 10 * np.log10(np.mean(10 ** (db / 10), 1))

    # L2R (no level matching): -1.9 dB
    assert abs(_power_db(level(tex)) - _power_db(level(plain))) < 0.5
    assert np.std(level(tex) - level(plain)) > 1.0  # the texture itself is kept


def test_identity(params: llsm.LLSMParams) -> None:
    """Identity."""
    pos = np.arange(len(params.f0), dtype=float)
    out = transfer_noise_texture(params, params, pos, frame_period=FP)
    assert _same(out, params)


def test_stretched(params: llsm.LLSMParams) -> None:
    """Stretched."""
    n = len(params.f0)
    pos = np.linspace(0, n - 1, 3 * n)
    plain = stretch_frames(params, pos, fs=FS, frame_period=FP, nfft=NFFT)
    tex = transfer_noise_texture(params, plain, pos, frame_period=FP)
    assert _same(
        plain, stretch_frames(params, pos, fs=FS, frame_period=FP, nfft=NFFT)
    )  # untouched
    assert tex.psdres is not None and plain.psdres is not None
    assert np.all(np.isfinite(tex.psdres)) and np.all(np.isfinite(tex.psd))
    assert np.all(tex.edc >= 0) and np.all(np.isfinite(tex.eenv_ampl))

    def repeat(x: np.ndarray) -> float:
        return float(np.mean(np.all(x[1:] == x[:-1], 1)))

    # nearest-frame PSDRES repeats ~2 of 3 frames; the texture keeps it moving
    assert repeat(plain.psdres) > 0.5 and repeat(tex.psdres) < 0.1
    _, _, nz = llsm.synthesize_parts(tex, FS, FP, seed=0)
    _, _, nz_ref = llsm.synthesize_parts(params, FS, FP, seed=0)
    assert np.all(np.isfinite(nz))
    # steady part (the last frames carry an analysis edge outlier in PSDRES)
    mid, mid_ref = slice(int(0.45 * FS), int(1.5 * FS)), slice(int(0.15 * FS), int(0.5 * FS))
    assert abs(_db(nz[mid]) - _db(nz_ref[mid_ref])) < 1.0
