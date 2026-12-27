"""wavehax (ONNX) の励起、0/1 と有声度の切り替え、resampler からの呼び出し。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from kuresampler2.resampler import KureResampler
from kuresampler2.vocoder import (
    HARMONIC_LEVEL,
    SoftVoicingVocoder,
    WavehaxVocoder,
    harmonics,
    load_vocoder,
)
from test_kure_utau_notes import OTO, _source_wav

from kuresampler2.config import KURE_CONFIG

HOP, FS = 240, 48000


class FakeSession:
    """入力を記録し、励起をそのまま返す。"""

    def __init__(self, voicing: str, dim: int, provider: str = 'CPUExecutionProvider') -> None:
        """Metadata を持つ。"""
        self.meta = {
            'voicing': voicing,
            'sample_rate': str(FS),
            'hop_length': str(HOP),
            'min_frames': '4',
        }
        self.dim, self.provider, self.feed = dim, provider, {}

    def get_modelmeta(self) -> SimpleNamespace:
        """Metadata。"""
        return SimpleNamespace(custom_metadata_map=self.meta)

    def get_inputs(self) -> list[SimpleNamespace]:
        """特徴量の形。"""
        return [SimpleNamespace(shape=[1, 'frames', self.dim])]

    def get_providers(self) -> list[str]:
        """実行環境。"""
        return [self.provider]

    def run(self, _: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        """励起を返す。"""
        self.feed = feed
        return [feed['prior']]


def _streams(n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    return rng.normal(size=(n, 3)), rng.normal(size=(n, 5))


def test_harmonics() -> None:
    """閉じた式が、倍音を 1 本ずつ足した和と一致する。F0 が 0 の所は 0。"""
    f0 = np.full(40, 250.0)
    y = harmonics(f0, HOP, FS, 0.3)
    p = 2 * np.pi * (250 / FS * np.arange(1, 40 * HOP + 1) + 0.3)
    n = FS // 2 // 250
    ref = HARMONIC_LEVEL * np.sqrt(2 / n) * sum(np.sin(k * p) for k in range(1, n + 1))
    np.testing.assert_allclose(y, ref, atol=1e-6)
    f0[20:] = 0
    y = harmonics(f0, HOP, FS)
    assert np.all(y[21 * HOP :] == 0)
    assert np.abs(y[: 19 * HOP]).max() > 0.1


@pytest.mark.parametrize('provider', ['CPUExecutionProvider', 'DmlExecutionProvider'])
def test_binary(provider: str) -> None:
    """特徴量は hmc と src だけ。seed が同じなら同じ音。"""
    hmc, src = _streams(20)
    s = FakeSession('binary', 8, provider)
    voc = WavehaxVocoder(s)
    f0 = np.r_[np.zeros(10), np.full(10, 200.0)]
    y = voc.synthesize(hmc, src, f0, seed=0)
    assert y.shape == (20 * HOP,)
    np.testing.assert_allclose(s.feed['features'][0], np.hstack([hmc, src]), rtol=1e-6)
    assert np.abs(y[: 9 * HOP]).max() < 0.06 < np.abs(y[11 * HOP :]).max()  # 無声は雑音だけ
    np.testing.assert_array_equal(y, voc.synthesize(hmc, src, f0, seed=0))
    with pytest.raises(ValueError, match='voicing'):
        SoftVoicingVocoder(s)


def test_soft() -> None:
    """V が最後の列に入り、倍音の大きさが sqrt(v) になる。"""
    hmc, src = _streams(30)
    f0, v = np.full(30, 200.0), np.r_[np.zeros(10), np.full(10, 0.25), np.full(10, 1.2)]
    s = FakeSession('soft', 9)
    voc = SoftVoicingVocoder(s)
    y = voc.synthesize(hmc, src, f0, v, seed=0)
    np.testing.assert_allclose(s.feed['features'][0, :, -1], np.clip(v, 0, 1))
    y = y - voc.synthesize(hmc, src, f0, v * 0, seed=0)  # 雑音を除く
    rms = [np.sqrt(np.mean(y[a * HOP : (a + 6) * HOP] ** 2)) for a in (2, 12, 22)]
    assert rms[0] == 0
    np.testing.assert_allclose(rms[1] / rms[2], 0.5, rtol=1e-3)
    with pytest.raises(ValueError, match='voicing v'):
        voc.synthesize(hmc, src, f0)
    with pytest.raises(ValueError, match='continuous F0'):
        voc.synthesize(hmc, src, f0 * 0, v)


@pytest.mark.parametrize('n', [1, 3, 4])
def test_short(n: int) -> None:
    """モデルの最短より短くても、長さは frame 数どおり。"""
    hmc, src = _streams(n)
    s = FakeSession('binary', 8)
    assert len(WavehaxVocoder(s).synthesize(hmc, src, np.full(n, 200.0))) == n * HOP
    assert s.feed['features'].shape[1] == 4
    with pytest.raises(ValueError, match='features'):
        WavehaxVocoder(FakeSession('binary', 7)).synthesize(hmc, src, np.full(n, 200.0))


def test_missing_model(tmp_path: Path) -> None:
    """モデルがなければ、場所を示すエラーになる。"""
    with pytest.raises(FileNotFoundError, match=r'none\.onnx'):
        load_vocoder(tmp_path / 'none.onnx')


@pytest.mark.skipif(not KURE_CONFIG.wavehax_file.is_file(), reason='needs the wavehax model')
def test_resampler(tmp_path: Path, clean_cache: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """実際のモデルで、llsm の直接合成と長さが同じで、音量も近い。"""
    src = tmp_path / 'ka.wav'
    _source_wav(src)
    y = {}
    for backend in ('llsm', 'wavehax'):
        monkeypatch.setattr(KURE_CONFIG, 'synth_backend', backend)
        out = tmp_path / f'{backend}.wav'
        KureResampler(
            str(src), str(out), 'A3', 100, '', OTO['offset'], 500,
            OTO['consonant'], OTO['cutoff'], 100, 0, '!120', 'AA',
        )  # fmt: skip
        y[backend] = sf.read(out)[0]
    a, b = y['llsm'], y['wavehax']
    assert len(a) == len(b)
    assert np.all(np.isfinite(b)) and np.abs(b).max() < 0.999
    assert abs(20 * np.log10(np.std(b) / np.std(a))) < 6
