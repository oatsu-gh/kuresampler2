"""UTAU のノート列を KureResampler で生成し、PyWavTool で結合して検査する。

パターン: 1 ノート / 3 ノート 1 フレーズ / 3 + 4 ノートの 2 フレーズ (休符をはさむ)。
原音は合成した「子音 (雑音) + 母音 (調波)」。
"""

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from kuresampler2.resampler import KureResampler

from PyWavTool import WavTool

FS = 44100
TEMPO = 120
# oto: offset, consonant, cutoff (負: offset からの長さ), preutterance, overlap (ms)
OTO = {'offset': 50.0, 'consonant': 120.0, 'cutoff': -700.0, 'pre': 80.0, 'ove': 30.0}
ENVELOPE = [0, 5, 35, 0, 100, 100, 0]  # p1 p2 p3 v1 v2 v3 v4 (+ ove)
REST = None

PATTERNS = {
    'one_note': [('A4', 500)],
    'one_phrase': [('C4', 500), ('E4', 250), ('G4', 750)],
    'two_phrases': [
        ('C4', 500), ('D4', 500), ('E4', 1000), (REST, 500),
        ('G4', 250), ('F4', 250), ('E4', 500), ('C4', 1000),
    ],
}  # fmt: skip


def _source_wav(path: Path) -> None:
    """子音 (60 ms の雑音) + 母音 (220 Hz、vibrato あり、約 1 s)。"""
    rng = np.random.default_rng(0)
    n_cons, n_vow = int(0.06 * FS), int(1.0 * FS)
    cons = 0.05 * rng.standard_normal(n_cons)
    t = np.arange(n_vow) / FS
    phase = 2 * np.pi * np.cumsum(220 * (1 + 0.01 * np.sin(2 * np.pi * 5.5 * t))) / FS
    formant = np.array(
        [np.exp(-0.5 * ((k * 220 - 750) / 350) ** 2) + 0.2 / k for k in range(1, 45)]
    )
    vow = sum(a * np.sin((k + 1) * phase) for k, a in enumerate(formant))
    vow = 0.3 * vow / np.max(np.abs(vow)) * np.minimum(1, t / 0.03)
    sf.write(path, np.concatenate([cons, vow]), FS, subtype='PCM_16')


def _render_song(notes: list, src: Path, workdir: Path) -> tuple[np.ndarray, list, float]:
    """UTAU と同じく resampler → wavtool を順に呼ぶ。

    返り値は (結合波形, wavtool 上の区間 [(開始 ms, 長さ ms)], 期待長 ms)。
    """
    out = str(workdir / 'song.wav')
    total_ms, segments = 0.0, []
    for i, (pitch, dur) in enumerate(notes):
        nxt = notes[i + 1][0] if i + 1 < len(notes) else REST
        pre, ove = (0.0, 0.0) if pitch is REST else (OTO['pre'], OTO['ove'])
        next_pre, next_ove = (0.0, 0.0) if nxt is REST else (OTO['pre'], OTO['ove'])
        # wavtool の長さ: 自ノート + 先行発声 - 次ノートの先行発声 + 次ノートのオーバーラップ
        wt_len = dur + pre - next_pre + next_ove
        tool = WavTool(out)
        if pitch is REST:
            tool.inputCheck(str(workdir / 'R.wav'))  # 存在しない → 無音
            tool.setEnvelope([0, 0])
        else:
            note_wav = workdir / f'note_{i:02d}.wav'
            req = math.ceil((wt_len + OTO['consonant']) / 50) * 50  # UTAU は 50 ms 単位で要求
            KureResampler(
                str(src), str(note_wav), pitch, 100, '', OTO['offset'], req, OTO['consonant'],
                OTO['cutoff'], 100, 0, f'!{TEMPO}', 'AA#3#ABACADAEAFAG',
            )  # fmt: skip
            tool.inputCheck(str(note_wav))
            assert not tool.error
            tool.setEnvelope([*ENVELOPE, ove])
        tool.applyData(0.0, wt_len)
        tool.write()
        ove = min(ove, total_ms)  # 先頭ノートは重ねる相手がない
        segments.append((total_ms - ove, wt_len))
        total_ms += wt_len - ove
    Path(out).write_bytes(Path(out + '.whd').read_bytes() + Path(out + '.dat').read_bytes())
    y, fs = sf.read(out)
    assert fs == FS
    return y, segments, total_ms


@pytest.mark.parametrize('name', list(PATTERNS))
def test_utau_notes(name: str, tmp_path: Path, clean_cache: None) -> None:
    """長さ、無音でない、クリップしない、NaN がない。休符は無音。"""
    src = tmp_path / 'ka.wav'
    _source_wav(src)
    notes = PATTERNS[name]
    y, segments, total_ms = _render_song(notes, src, tmp_path)

    assert np.all(np.isfinite(y))
    assert abs(len(y) - total_ms * FS / 1000) <= 0.002 * FS * len(notes)
    assert np.max(np.abs(y)) < 0.999, 'clipped'
    for i, ((pitch, _), (start, length)) in enumerate(zip(notes, segments, strict=True)):
        a, b = int((start + 40) * FS / 1000), int((start + length - 40) * FS / 1000)
        rms = float(np.sqrt(np.mean(y[a:b] ** 2)))
        if pitch is REST:
            assert rms < 1e-3, f'note {i} (rest) is not silent: {rms}'
        else:
            assert rms > 0.01, f'note {i} ({pitch}) is silent: {rms}'
    assert src.with_name('ka_llsm_48000_5ms.npz').exists()  # 分析キャッシュ


def test_fallbacks(tmp_path: Path, clean_cache: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stretch / pitch / flags が無いときの仮実装 (線形補間、F0 差し替え、no-op) でも鳴る。"""
    import kuresampler2.resampler as kr

    monkeypatch.setattr(kr, 'stretch_frames', kr._linear_stretch)
    monkeypatch.setattr(kr, 'shift_pitch', kr._replace_f0)
    monkeypatch.setattr(kr, 'apply_flags', kr._no_flags)
    src = tmp_path / 'ka.wav'
    _source_wav(src)
    y, _, total_ms = _render_song(PATTERNS['one_phrase'], src, tmp_path)
    assert np.all(np.isfinite(y))
    assert abs(len(y) - total_ms * FS / 1000) <= 0.006 * FS
    assert np.sqrt(np.mean(y**2)) > 0.01 and np.max(np.abs(y)) < 0.999


def test_l2r_flags(tmp_path: Path, clean_cache: None) -> None:
    """L2R の F / T を上流の flag と共存して解析し、指定しても鳴る。"""
    src = tmp_path / 'ka.wav'
    _source_wav(src)
    out = tmp_path / 'out.wav'
    r = KureResampler(
        str(src), str(out), 'E5', 100, 'g-5F50T-6Hb120', OTO['offset'], 500,
        OTO['consonant'], OTO['cutoff'], 100, 0, f'!{TEMPO}', 'AA',
    )  # fmt: skip
    assert r.extra_flags == {'F': 50, 'T': -6}
    assert r.flags['g'] == -5 and r.flags['Hb'] == 120
    y, _ = sf.read(out)
    assert np.all(np.isfinite(y)) and np.sqrt(np.mean(y**2)) > 0.01
