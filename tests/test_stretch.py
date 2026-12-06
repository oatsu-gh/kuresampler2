"""Tests for kuresampler2.stretch (layer-1 frame interpolation)."""

import dataclasses

import numpy as np
import pytest
from scipy.signal import lfilter

pytest.importorskip('pyllsm2')
from kuresampler2.layer1_utils import akima, copy_params
from kuresampler2.stretch import detect_transients, smooth_layer1, stretch_frames
from kuresampler2.timing import resample_timing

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


def _stretch(
    p: llsm.LLSMParams, pos: np.ndarray, *, noise_texture: bool = False, smooth: bool = False
) -> llsm.LLSMParams:
    return stretch_frames(
        p, pos, fs=FS, frame_period=FP, nfft=NFFT, noise_texture=noise_texture, smooth=smooth
    )


def test_akima_linear_and_endpoints() -> None:
    """Akima linear and endpoints."""
    t = np.linspace(0, 1, 11)
    np.testing.assert_allclose(akima(0.0, 1.0, 2.0, 3.0, t), 1 + t)
    assert akima(5.0, 1.0, 7.0, -3.0, np.array(0.0)) == 1.0
    assert akima(5.0, 1.0, 7.0, -3.0, np.array(1.0)) == 7.0


def test_identity(params: llsm.LLSMParams) -> None:
    """Identity."""
    before = copy_params(params)
    out = _stretch(params, np.arange(len(params.f0), dtype=float), noise_texture=True)
    assert _same(out, params)
    assert _same(params, before)  # input untouched


@pytest.mark.parametrize('ratio', [0.5, 2.0, 3.3])
def test_stretch_synthesis(params: llsm.LLSMParams, ratio: float) -> None:
    """Stretch synthesis."""
    n = len(params.f0)
    m = int(n * ratio)
    pos = np.linspace(0, n - 1, m)
    for extra in (False, True):
        out = _stretch(params, pos, noise_texture=extra, smooth=extra)
        assert len(out.f0) == m and out.vt.shape == (m, NFFT // 2 + 1)
        for f in dataclasses.fields(out):
            v = getattr(out, f.name)
            assert v is None or np.all(np.isfinite(v)), f.name
        assert np.all(out.nhar <= np.floor(FS / 2 / np.maximum(out.f0, 1)))
        _, s_ref, n_ref = llsm.synthesize_parts(params, FS, FP, seed=0)
        y, s, nz = llsm.synthesize_parts(out, FS, FP, seed=0)
        assert len(y) == m * HOP and np.all(np.isfinite(y))
        v0, v1 = int(0.15 * FS), int(0.15 * FS * ratio)
        assert abs(_db(s[v1:]) - _db(s_ref[v0:])) < 1.0
        # Noise-level bounds from 474 real vowels x ratio 0.5-4 x 3 seeds
        # (.temp/kure_noise_threshold.md): base |d| <= 2.63 dB; the texture transfer
        # lowers the level (PSD_CLAMP clips loud frames): -5.18 <= d, p99.9 3.29 dB.
        lo, hi = (-6.0, 3.0) if extra else (-3.0, 3.0)
        assert lo < _db(nz[v1:]) - _db(n_ref[v0:]) < hi


def test_vuv_fade_and_transient(params: llsm.LLSMParams) -> None:
    """Vuv fade and transient."""
    n = len(params.f0)
    vu = int(np.argmax(params.f0 > 0))  # first voiced frame
    out = _stretch(params, np.array([vu - 0.5, vu - 0.25]))
    assert np.all(out.f0 > 0)  # voiced frame's f0 at the V/UV transition
    assert out.vt[0].mean() < params.vt[vu].mean()  # faded in
    vt = np.zeros((n, NFFT // 2 + 1))
    vt[n // 2 :] = 20.0
    assert np.where(detect_transients(vt))[0].tolist() == [n // 2]


def test_transient_protect_only_in_consonant(params: llsm.LLSMParams) -> None:
    """過渡部の最近傍保持は子音部 (原音の con より前) だけ: 母音の伸長部では補間する。"""
    p = copy_params(params)
    n, k = len(p.f0), 80  # 過渡部 (vt の段差) を母音の中 (con より後) に置く
    p.vt[k:] += 20.0
    assert detect_transients(p.vt)[k]
    tm = resample_timing(
        n, thop_origin=FP / 1000, thop=FP / 1000, velocity=100, offset=0, cutoff=0,
        consonant=200, length=2000, fill=0, loop=False, frame_offset=0.0,
    )  # fmt: skip
    assert tm.consonant.any() and not tm.consonant.all()
    assert np.all(tm.src_pos[tm.consonant] < 40 + 1e-6)  # con = 200 ms = 40 frames
    near = (np.abs(tm.src_pos - k) < 1) & (np.abs(tm.src_pos % 1 - 0.5) < 0.4)
    assert near.any() and not tm.consonant[near].any()
    nearest = np.rint(tm.src_pos[near]).astype(int)
    everywhere = _stretch(p, tm.src_pos)  # protect=None: 全体で保持
    np.testing.assert_array_equal(everywhere.vt[near], p.vt[nearest])
    out = stretch_frames(p, tm.src_pos, fs=FS, frame_period=FP, nfft=NFFT, protect=tm.consonant)
    assert np.all(np.abs(out.vt[near] - p.vt[nearest]).max(1) > 1.0)  # 補間された


def test_smooth_keeps_shape(params: llsm.LLSMParams) -> None:
    """Smooth keeps shape."""
    out = smooth_layer1(params)
    assert out.psi.shape == params.psi.shape
    assert np.abs(out.vt - params.vt).max() <= 1.0 + 1e-9
