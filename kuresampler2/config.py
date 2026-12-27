"""kuresampler2 の設定。上流の ``config.CONFIG`` は書き換えず、``KURE_CONFIG`` を使う。"""

import dataclasses
from pathlib import Path

from config import Config


@dataclasses.dataclass
class KureConfig(Config):
    """LLSM 用の設定を足した ``Config``。

    ``sample_rate`` は LLSM の分析・合成の rate。UTAU の入出力 wav は上流の
    ``CONFIG.sample_rate`` のままで、間は ``resample_poly`` で変換する。
    """

    sample_rate: int = 48000
    frame_period: float = 5.0  # ms。sample_rate * frame_period / 1000 は整数にする
    nfft: int = 2048  # layer1 の VT の FFT 長 (nnsvs.llsm.NFFT と一致させる)
    synth_backend: str = 'llsm'  # 'llsm' (pyllsm2 の直接合成) / 'wavehax' (vocoder.py)
    wavehax_path: str = './models/wavehax/model.onnx'  # 相対パスは repo root から
    f0_floor: float = 60.0
    f0_ceil: float = 1100.0
    synth_seed: int | None = 0  # 雑音 (libllsm2 と wavehax の励起) の seed (None で固定しない)

    def __post_init__(self) -> None:
        """上流の検査に加え、hop が整数になることを確認する。"""
        super().__post_init__()
        if not float(self.hop).is_integer():
            msg = f'sample_rate * frame_period / 1000 must be an integer, got {self.hop}'
            raise ValueError(msg)

    @property
    def hop(self) -> int | float:
        """LLSM の hop (samples)。"""
        hop = self.sample_rate * self.frame_period / 1000
        return int(hop) if float(hop).is_integer() else hop

    @property
    def wavehax_file(self) -> Path:
        """``wavehax_path`` の絶対パス。"""
        return Path(__file__).resolve().parent.parent / self.wavehax_path

    @property
    def thop(self) -> float:
        """LLSM の hop (秒)。"""
        return self.frame_period / 1000


KURE_CONFIG = KureConfig()
