"""Tests for kuresampler2.pitch (layer-1 pitch shift)."""

import dataclasses

import numpy as np
import pytest
from scipy.signal import lfilter

pytest.importorskip('pyllsm2')
from kuresampler2.layer1_utils import copy_params
from kuresampler2.pitch import shift_pitch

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


def test_identity(params: llsm.LLSMParams) -> None:
    """Identity."""
    before = copy_params(params)
    out = shift_pitch(params, params.f0, fs=FS, nfft=NFFT)
    assert _same(out, params)
    assert _same(params, before)


@pytest.mark.parametrize('ratio', [0.5, 0.8, 1.26, 2.0])
def test_shift(params: llsm.LLSMParams, ratio: float) -> None:
    """Shift."""
    out = shift_pitch(params, params.f0 * ratio, fs=FS, nfft=NFFT)
    v = params.f0 > 0
    np.testing.assert_allclose(out.f0[v], params.f0[v] * ratio)
    assert np.all(out.f0[~v] == 0)
    cap = np.minimum(llsm.MAXNHAR, np.floor(FS / 2 / out.f0[v]))
    assert np.all(out.nhar[v] == cap)  # extended (pitch down) or truncated (up)
    assert np.all(out.psi[np.arange(out.psi.shape[1])[None, :] >= out.nhar[:, None]] == 0)
    np.testing.assert_allclose(
        out.vt[v],
        np.maximum(params.vt[v] + 20 * np.log10(1 / ratio), np.minimum(params.vt[v], -80)),
    )
    y, s, _ = llsm.synthesize_parts(out, FS, FP, seed=0)
    assert len(y) == len(params.f0) * HOP and np.all(np.isfinite(y))
    assert -40 < _db(s) < 0


def test_extension_continuity(params: llsm.LLSMParams) -> None:
    """Extension continuity."""
    i = int(np.argmax(params.f0 > 0)) + 20
    out = shift_pitch(params, params.f0 * 0.5, fs=FS, nfft=NFFT)
    n0 = params.nhar[i]
    assert out.nhar[i] > n0
    np.testing.assert_array_equal(out.psi[i, :n0], params.psi[i, :n0])
    step = np.abs(np.angle(np.exp(1j * np.diff(out.psi[i, n0 - 4 : n0 + 4]))))
    assert step.max() < np.pi


def test_unvoiced_target(params: llsm.LLSMParams) -> None:
    """Unvoiced target."""
    f0 = params.f0.copy()
    f0[-10:] = 0
    out = shift_pitch(params, f0, fs=FS, nfft=NFFT)
    assert np.all(out.f0[-10:] == 0) and np.all(out.nhar[-10:] == 0)
    with pytest.raises(ValueError):
        shift_pitch(params, f0[:-1], fs=FS, nfft=NFFT)
