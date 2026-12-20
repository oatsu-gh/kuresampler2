"""Tests for kuresampler2.flags (layer-1 UTAU flags)."""

import dataclasses

import numpy as np
import pytest
from scipy.signal import lfilter

pytest.importorskip('pyllsm2')
from kuresampler2.flags import FLAG_RANGES, apply_flags, flag_value, parse_extra_flags
from kuresampler2.layer1_utils import copy_params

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


def _levels(p: llsm.LLSMParams) -> tuple[float, float]:
    _, s, nz = llsm.synthesize_parts(p, FS, FP, seed=0)
    return _db(s[int(0.15 * FS) :]), _db(nz)


def test_identity(params: llsm.LLSMParams) -> None:
    """Identity."""
    before = copy_params(params)
    for flags in ({}, {'Hb': None, 'g': 0, 'B': 50, 't': 30, 'unknown': 5}):
        assert _same(apply_flags(params, flags, fs=FS, nfft=NFFT), params)
    assert _same(params, before)


def test_flag_value() -> None:
    """Flag value."""
    assert flag_value({'Hb': 9999}, 'Hb') == 500
    assert flag_value({'g': None}, 'g') == 0
    assert set(FLAG_RANGES) >= {'Hb', 'Hv', 'Ht', 'g', 'B', 'F'}


def test_gains(params: llsm.LLSMParams) -> None:
    """Gains."""
    s0, n0 = _levels(params)
    s, n = _levels(apply_flags(params, {'Hb': 200}, fs=FS, nfft=NFFT))
    assert abs(s - s0) < 0.1 and abs(n - n0 - 6.02) < 0.2
    s, n = _levels(apply_flags(params, {'Hv': 50}, fs=FS, nfft=NFFT))
    assert abs(s - s0 + 6.02) < 0.2 and abs(n - n0) < 0.1
    out = apply_flags(params, {'B': 100}, fs=FS, nfft=NFFT)
    s, n = _levels(out)
    assert s < s0 - 20 and n > n0 + 6
    # the level goes through psd only; scaling edc would just thin the eenv depth
    np.testing.assert_array_equal(out.edc, params.edc)


def test_spectral_flags(params: llsm.LLSMParams) -> None:
    """Spectral flags."""
    v = params.f0 > 0
    out = apply_flags(params, {'Ht': 50}, fs=FS, nfft=NFFT)
    np.testing.assert_allclose(out.rd[v], np.clip(params.rd[v] / np.sqrt(2), *llsm.RD_RANGE))
    peak = int(np.argmax(params.vt[v][20, 20:400])) + 20
    out = apply_flags(params, {'g': 100}, fs=FS, nfft=NFFT)
    assert int(np.argmax(out.vt[v][20, 20:400])) + 20 < peak  # formants down
    for flags in ({'T': 6}, {'T': -6}, {'D': 100}, {'Hr': 100}, {'B': 0}, {'Hb': 0, 'Hv': 0}):
        out = apply_flags(params, flags, fs=FS, nfft=NFFT)
        y = llsm.synthesize(out, FS, FP, seed=0)
        assert np.all(np.isfinite(y)), flags


def test_parse_extra_flags() -> None:
    """F / T は上流の flag と共存して読める (上流の flag_re は F / T を拾わない)."""
    from util.parse_utau import flag_re

    assert parse_extra_flags('F50T-6') == {'F': 50, 'T': -6}
    s = 'g-5B30F0Hb120T+3t10Y5'
    assert parse_extra_flags(s) == {'F': 0, 'T': 3}
    assert dict(flag_re.findall(s)) == {'g': '-5', 'B': '30', 'Hb': '120', 't': '10'}
    assert parse_extra_flags('Hv50/t-3') == {}


def _peak(p: llsm.LLSMParams, v: np.ndarray) -> int:
    return int(np.argmax(p.vt[v][20, 20:400])) + 20


def test_formant_follow_direction(params: llsm.LLSMParams) -> None:
    """F100: ピッチを上げるとフォルマントも上がる。F0: 動かない (llsm の包絡のまま)."""
    v = params.f0 > 0
    peak = _peak(params, v)
    up = apply_flags(params, {'F': 100}, fs=FS, nfft=NFFT, pitch_ratio=1.5)
    assert _peak(up, v) > peak
    assert _peak(apply_flags(params, {}, fs=FS, nfft=NFFT, pitch_ratio=1.5), v) == _peak(up, v)
    half = apply_flags(params, {'F': 50}, fs=FS, nfft=NFFT, pitch_ratio=1.5)
    assert peak < _peak(half, v) < _peak(up, v)
    fixed = apply_flags(params, {'F': 0}, fs=FS, nfft=NFFT, pitch_ratio=1.5)
    np.testing.assert_array_equal(fixed.vt, params.vt)
    small = apply_flags(params, {'F': 100}, fs=FS, nfft=NFFT, pitch_ratio=1.03)
    np.testing.assert_array_equal(small.vt, params.vt)  # |ratio - 1| < 0.05 はスキップ
