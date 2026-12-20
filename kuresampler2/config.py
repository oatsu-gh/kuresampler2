"""kuresampler2 の設定。上流の ``config.CONFIG`` は書き換えず、``KURE_CONFIG`` を使う。"""

import dataclasses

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
    synth_backend: str = 'llsm'  # 'llsm' (pyllsm2 の debug 合成) / 'wavehax' (保留)
    f0_floor: float = 60.0
    f0_ceil: float = 1100.0
    synth_seed: int | None = 0  # libllsm2 の雑音生成の seed (None で固定しない)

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
    def thop(self) -> float:
        """LLSM の hop (秒)。"""
        return self.frame_period / 1000


KURE_CONFIG = KureConfig()
