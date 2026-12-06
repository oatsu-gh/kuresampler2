"""kuresampler2.timing / pitch_curve が上流 ``Resampler.resample`` 内の値と一致するか。

上流の vocoder (onnx) を偽物に差し替え、mel の 1 行目に原音フレーム番号を入れて
``resample`` を実行する。vocoder に渡った mel (= 補間後のフレーム位置)、F0、
保存される wav の長さを、``resample_timing`` と ``pitch_curve`` の結果と比べる。
"""

from typing import Any

import backend.resampler as upstream
import numpy as np
import pytest
from backend import models
from config import CONFIG
from kuresampler2.resampler import pitch_curve
from kuresampler2.timing import resample_timing

N_SRC = 400  # 原音の mel フレーム数 (origin_hop_size 128 で約 1.16 s)

# (velocity, flags, offset, length, consonant, cutoff, tempo, pitch_string)
CASES = [
    (100, '', 50, 600, 100, -500, '!120', 'AA#5#'),
    (100, '', 0, 2000, 120, 30, '!120', 'AA'),
    (150, '', 30, 300, 60, -200, '!90', 'AAABACAD#3#'),
    (60, 'He', 80, 1500, 150, 50, '!150', 'AB#2#AC'),
    (100, 'A30', 100, 100, 300, 100, '!120', 'AA#9#'),
    (100, '', 200, 800, 200, -200, '!120', 'AA'),  # 固定子音のみ (end == con)
    (100, '', 400, 500, 50, 0, '!100', '/w/w/w'),
]


class _FakeOrt:
    def __init__(self) -> None:
        self.inputs: dict[str, np.ndarray] = {}

    def run(self, _names: Any, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:  # noqa: ANN401
        self.inputs = inputs
        n = inputs['mel'].shape[1] * CONFIG.hop_size
        return [np.zeros((1, n), np.float32)]


@pytest.mark.parametrize('loop_mode', [False, True])
@pytest.mark.parametrize('case', CASES)
def test_timing_matches_upstream(
    case: tuple, loop_mode: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同じ UTAU 引数で、上流と kuresampler2 の時間の対応・F0・出力長が一致する。"""
    velocity, flags, offset, length, consonant, cutoff, tempo, pitch_string = case
    fake = _FakeOrt()
    saved: dict[str, np.ndarray] = {}
    monkeypatch.setattr(CONFIG, 'model_type', 'onnx')
    monkeypatch.setattr(CONFIG, 'auto_vocal_fry', False)
    monkeypatch.setattr(CONFIG, 'loop_mode', loop_mode)
    monkeypatch.setattr(models, 'ort_session', fake)
    monkeypatch.setattr(upstream, 'save_wav', lambda _loc, x: saved.setdefault('render', x))

    r = upstream.Resampler(
        'in.wav', 'out.wav', 'A4', velocity, flags, offset, length, consonant, cutoff,
        100, 0, tempo, pitch_string, auto_render=False,
    )  # fmt: skip
    mel = np.zeros((2, N_SRC), np.float32)
    mel[0] = np.arange(N_SRC)
    r.resample({'mel_origin': mel, 'scale': 1.0})

    thop = CONFIG.hop_size / CONFIG.sample_rate
    tm = resample_timing(
        N_SRC,
        thop_origin=CONFIG.origin_hop_size / CONFIG.sample_rate,
        thop=thop,
        velocity=r.velocity,
        offset=r.offset,
        cutoff=r.cutoff,
        consonant=r.consonant,
        length=r.length,
        fill=CONFIG.fill,
        loop=loop_mode or r.flags.get('He', 0) != 0,
    )
    up_pos = fake.inputs['mel'][0, :, 0]
    np.testing.assert_allclose(tm.src_pos, up_pos, atol=1e-3)

    t = np.arange(len(up_pos)) * thop
    _, f0 = pitch_curve(r.pitchbend, r.pitch, r.flags, r.tempo, tm.new_start, t)
    np.testing.assert_allclose(f0, fake.inputs['f0'][0], rtol=1e-5)

    sr = CONFIG.sample_rate
    cut_l = max(0, int(tm.new_start * sr))
    cut_r = max(cut_l + 1, int(tm.new_end * sr))
    # 上流は vocoder 出力が足りないと短くなる (kuresampler2 は 0 で埋める)
    assert len(saved['render']) == min(cut_r, len(up_pos) * CONFIG.hop_size) - cut_l


def test_frame_offset_zero_is_shifted_grid() -> None:
    """frame_offset=0 (LLSM) でも、等倍・伸縮なしなら原音フレームをそのまま辿る。"""
    tm = resample_timing(
        200, thop_origin=0.005, thop=0.005, velocity=100, offset=0, cutoff=0,
        consonant=0, length=500, fill=0, loop=False, frame_offset=0.0,
    )  # fmt: skip
    assert tm.scaling_ratio == 1.0
    np.testing.assert_allclose(tm.src_pos[:100], np.arange(100), atol=1e-9)
