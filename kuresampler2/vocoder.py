"""LLSM の特徴量から wavehax (ONNX) で合成する。PyTorch は使わない。

ONNX は ``wavehax-export-onnx`` で作る。入力は正規化前の特徴量 (hmc, src) と励起の波形で、励起は
このファイルで作る。V/UV の仕様は ONNX の metadata ``voicing`` で決まり、クラスで分ける。

- ``binary``: ``WavehaxVocoder``。無声の frame は F0 = 0
- ``soft``: ``SoftVoicingVocoder``。F0 は全 frame で連続、有声度 v (0〜1) を別に渡す

励起は wavehax (https://github.com/chomeyama/wavehax、MIT) の ``generate_pcph_closed_form`` と
``generate_soft_pcph`` を numpy に移植したもの。
"""

import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

# onnxruntime が Microsoft へ利用情報を送るのを止める (import の前に必要)
os.environ.setdefault('ORT_DISABLE_TELEMETRY', '1')

HARMONIC_LEVEL = 0.1  # 倍音の合計の大きさ
NOISE_LEVEL = 0.01


def upsample(x: np.ndarray, hop: int) -> np.ndarray:
    """Frame ごとの値を sample ごとに線形補間する (frame の中心が基準、両端は一定)。"""
    t = (np.arange(len(x) * hop) + 0.5) / hop - 0.5
    return np.interp(t, np.arange(len(x)), x)


def harmonics(f0: np.ndarray, hop: int, fs: int, init_phase: float = 0.0) -> np.ndarray:
    """F0 (T,) の全倍音 (Nyquist まで、sin) の和。F0 が 0 の所は 0。位相は float64 で積算する。"""
    f = upsample(np.asarray(f0, np.float64), hop)
    out = np.zeros(len(f))
    on = f > 0
    phase = (2 * np.pi * ((np.cumsum(f) / fs + init_phase) % 1.0))[on]
    n = np.floor(fs / 2 / np.maximum(f[on], 1e-5))
    # sum_k sin(k p) = (cos(p / 2) - cos((n + 1/2) p)) / (2 sin(p / 2))
    den = 2 * np.sin(phase / 2)
    ok = np.abs(den) > 1e-6
    num = np.cos(phase / 2) - np.cos((n + 0.5) * phase)
    total = np.divide(num, den, out=np.zeros_like(num), where=ok)
    out[on] = total * HARMONIC_LEVEL * np.sqrt(2 / np.maximum(n, 1))
    return out


class WavehaxVocoder:
    """0/1 の V/UV で学習した wavehax。"""

    voicing = 'binary'

    def __init__(self, session: Any) -> None:  # noqa: ANN401  # onnxruntime.InferenceSession
        """``session`` の metadata から設定を読む。"""
        meta = session.get_modelmeta().custom_metadata_map
        if meta.get('voicing') != self.voicing:
            raise ValueError(f'voicing {meta.get("voicing")!r} is not {self.voicing!r}')
        self.session = session
        self.sample_rate = int(meta['sample_rate'])
        self.hop = int(meta['hop_length'])
        self.min_frames = int(meta['min_frames'])
        self.dim = session.get_inputs()[0].shape[2]
        # CPU 以外 (DirectML 等) は同時に実行できないことがある
        on_cpu = session.get_providers()[0] == 'CPUExecutionProvider'
        self._lock = None if on_cpu else threading.Lock()

    def features(self, hmc: np.ndarray, src: np.ndarray, v: np.ndarray | None) -> np.ndarray:
        """ONNX に渡す特徴量 (T, dim)。"""
        return np.concatenate([hmc, src], axis=1)

    def excitation(
        self, f0: np.ndarray, v: np.ndarray | None, rng: np.random.Generator
    ) -> np.ndarray:
        """励起の波形 (T * hop,)。"""
        noise = rng.standard_normal(len(f0) * self.hop) * NOISE_LEVEL
        return harmonics(f0, self.hop, self.sample_rate, rng.random()) + noise

    def synthesize(
        self,
        hmc: np.ndarray,
        src: np.ndarray,
        f0: np.ndarray,
        v: np.ndarray | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """``hmc`` (T, 60)、``src`` (T, 233)、``f0`` (T,) Hz、``v`` (T,) → 波形 (T * hop,)。"""
        size = len(f0) * self.hop
        if (n := self.min_frames - len(f0)) > 0:  # 最後の frame を繰り返す
            hmc, src = (np.pad(x, ((0, n), (0, 0)), 'edge') for x in (hmc, src))
            f0 = np.pad(f0, (0, n), 'edge')
            v = None if v is None else np.pad(v, (0, n), 'edge')
        x = self.features(hmc, src, v)
        if x.shape[1] != self.dim:
            raise ValueError(f'{x.shape[1]} features, the model needs {self.dim}')
        prior = self.excitation(f0, v, np.random.default_rng(seed))
        feed = {
            'features': x[None].astype(np.float32),
            'prior': prior[None, None].astype(np.float32),
        }
        if self._lock is None:
            (y,) = self.session.run(['waveform'], feed)
        else:
            with self._lock:
                (y,) = self.session.run(['waveform'], feed)
        return y[0, 0, :size]


class SoftVoicingVocoder(WavehaxVocoder):
    """有声度 v (0〜1) で学習した wavehax (``SoftVoicingWavehaxGenerator``)。"""

    voicing = 'soft'

    def features(self, hmc: np.ndarray, src: np.ndarray, v: np.ndarray | None) -> np.ndarray:
        """V を最後の列に足す。"""
        return np.concatenate([super().features(hmc, src, v), self._check(v)[:, None]], axis=1)

    def excitation(
        self, f0: np.ndarray, v: np.ndarray | None, rng: np.random.Generator
    ) -> np.ndarray:
        """倍音の振幅に sqrt(v) を掛ける (v はパワーの割合)。"""
        if np.min(f0) <= 0:
            raise ValueError('soft voicing needs a continuous F0 (> 0)')
        gain = np.sqrt(upsample(self._check(v), self.hop))
        noise = rng.standard_normal(len(f0) * self.hop) * NOISE_LEVEL
        return harmonics(f0, self.hop, self.sample_rate, rng.random()) * gain + noise

    @staticmethod
    def _check(v: np.ndarray | None) -> np.ndarray:
        if v is None:
            raise ValueError('this model needs the voicing v (0-1) of every frame')
        return np.clip(v, 0, 1)


VOCODERS = {c.voicing: c for c in (WavehaxVocoder, SoftVoicingVocoder)}


_vocoders: dict[Path, WavehaxVocoder] = {}
_load_lock = threading.Lock()


def load_vocoder(path: str | Path) -> WavehaxVocoder:
    """ONNX を読み込み、V/UV の仕様に合うクラスで返す。実行環境 (CPU / GPU) は上流の設定に従う。"""
    from util.model_loader import create_onnx_session

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'wavehax model not found: {path}')
    session = create_onnx_session(path, 'wavehax')
    voicing = session.get_modelmeta().custom_metadata_map.get('voicing', '')
    if voicing not in VOCODERS:
        raise ValueError(f'{path}: unknown voicing {voicing!r} (export with wavehax-export-onnx)')
    return VOCODERS[voicing](session)


def get_vocoder(path: Path) -> WavehaxVocoder:
    """``load_vocoder`` の結果を使い回す。"""
    with _load_lock:
        if path not in _vocoders:
            _vocoders[path] = load_vocoder(path)
        return _vocoders[path]
