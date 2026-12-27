"""LLSM layer1 で分析・伸縮・合成する ``Resampler``。

``__init__`` (UTAU 引数と flag の解析) と ``render`` (統計) は上流を継承し
(上流が解析しない L2R の ``F`` / ``T`` flag は ``__init__`` で追加解析する)、
``get_features`` / ``generate_features`` / ``resample`` を override する。
``pitch_curve`` と ``amplitude_modulation`` は openhachimi/hifisampler (Apache-2.0)
commit 9bd0dfc の ``backend/resampler.py`` 478-497, 586-611 行から移植した。
"""

import dataclasses
import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyworld
import scipy.interpolate as interp
from backend.resampler import Resampler
from config import CONFIG  # 入出力 wav の rate (read_wav / save_wav が使う) のためだけに参照
from nnsvs.llsm import LLSMParams
from scipy.signal import resample_poly
from util.audio import _peak_abs, loudness_norm, read_wav, save_wav
from util.cache_manager import cache_manager
from util.growl import growl
from util.parse_utau import midi_to_hz

from kuresampler2.config import KURE_CONFIG
from kuresampler2.timing import resample_timing
from kuresampler2.vocoder import get_vocoder
from nnsvs import llsm

_NULL_OUTPUTS = ('nul', r'\\.\nul', '//./nul', '/dev/null')
_CONTINUOUS = ('rd', 'vt', 'psd', 'psdres', 'edc', 'eenv_ampl')
_NEAREST = ('f0', 'psi', 'nhar', 'eenv_phse')


# ---------------------------------------------------------------- fallbacks
def _linear_stretch(
    params: LLSMParams,
    src_pos: np.ndarray,
    *,
    fs: int,  # stretch.stretch_frames と同じ signature
    frame_period: float,
    nfft: int,
    protect: np.ndarray | None = None,
) -> LLSMParams:
    """``stretch.stretch_frames`` の仮実装: 連続量は線形補間、F0・位相・nhar は最近傍。"""
    n = len(params.f0)
    pos = np.clip(src_pos, 0, n - 1)
    i0 = np.floor(pos).astype(np.intp)
    i1 = np.minimum(i0 + 1, n - 1)
    nearest = np.rint(pos).astype(np.intp)
    out: dict[str, Any] = {}
    for name in _CONTINUOUS:
        x = getattr(params, name)
        if x is None:
            out[name] = None
            continue
        w = (pos - i0).reshape((-1,) + (1,) * (x.ndim - 1))
        out[name] = x[i0] * (1 - w) + x[i1] * w
    for name in _NEAREST:
        out[name] = getattr(params, name)[nearest].copy()
    return dataclasses.replace(params, **out)


def _replace_f0(params: LLSMParams, f0_new: np.ndarray, *, fs: int, nfft: int) -> LLSMParams:
    """``pitch.shift_pitch`` の仮実装: F0 を差し替え、nhar を Nyquist 以下に制限する。"""
    f0 = np.where(params.f0 > 0, f0_new, 0.0)
    nmax = np.floor(fs / 2 / np.maximum(f0, 1e-6)).astype(int)
    nhar = np.where(f0 > 0, np.minimum(params.nhar, nmax), 0)
    return dataclasses.replace(params, f0=f0, nhar=nhar)


def _no_flags(
    params: LLSMParams,
    flags: Mapping[str, int | None],
    *,
    fs: int,
    nfft: int,
    pitch_ratio: np.ndarray | float | None = None,
) -> LLSMParams:
    """``flags.apply_flags`` の仮実装: 何もしない。"""
    return params


try:
    from kuresampler2.stretch import stretch_frames
except ImportError:
    stretch_frames = _linear_stretch
try:
    from kuresampler2.pitch import shift_pitch
except ImportError:
    shift_pitch = _replace_f0
try:
    from kuresampler2.flags import apply_flags, parse_extra_flags
except ImportError:
    apply_flags = _no_flags

    def parse_extra_flags(flags: str) -> dict[str, int]:
        """``flags.parse_extra_flags`` の仮実装: 何も解析しない。"""
        return {}


# ---------------------------------------------------------------- helpers
def params_to_dict(p: LLSMParams) -> dict[str, np.ndarray]:
    """Npz キャッシュ用に ``LLSMParams`` を dict にする (``psdres=None`` は省く)。"""
    d = dataclasses.asdict(p)
    return {k: v for k, v in d.items() if v is not None}


def params_from_dict(d: Mapping[str, Any]) -> LLSMParams:
    """``params_to_dict`` の逆 (キャッシュの配列は読み取り専用なので copy する)。"""
    psdres = np.array(d['psdres']) if 'psdres' in d else None
    return LLSMParams(
        f0=np.array(d['f0']),
        rd=np.array(d['rd']),
        vt=np.array(d['vt']),
        psi=np.array(d['psi']),
        nhar=np.array(d['nhar']),
        psd=np.array(d['psd']),
        psdres=psdres,
        edc=np.array(d['edc']),
        eenv_ampl=np.array(d['eenv_ampl']),
        eenv_phse=np.array(d['eenv_phse']),
    )


def pitch_curve(
    pitchbend: np.ndarray,
    pitch: float,
    flags: Mapping[str, Any],
    tempo: float,
    new_start: float,
    t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """ピッチベンドから、時刻 ``t`` (出力 wav 基準、秒) の (MIDI ノート番号, F0 Hz) を返す。"""
    midi = np.asarray(pitchbend, np.float64) / 100 + pitch
    if flags.get('t'):
        midi = midi + np.clip(flags['t'], -120, 120) / 10
    t_pitch = 60 * np.arange(len(midi)) / (tempo * 96) + new_start
    if len(midi) < 2 or np.all(midi == midi[0]):
        const = float(midi[0]) if len(midi) else float(pitch)
        return np.full(len(t), const), np.full(len(t), float(midi_to_hz(const)))
    pitch_render = interp.Akima1DInterpolator(t_pitch, midi)(np.clip(t, new_start, t_pitch[-1]))
    return pitch_render, np.asarray(midi_to_hz(pitch_render), np.float64)


def amplitude_modulation(
    render: np.ndarray,
    a_flag: float,
    pitch_render: np.ndarray,
    t: np.ndarray,
    thop: float,
    new_start: float,
    new_end: float,
) -> np.ndarray:
    """Apply the A flag: ピッチの傾きに応じて振幅を変える。"""
    if len(pitch_render) <= 1 or len(t) <= 1 or len(render) == 0:
        logging.warning('Not enough pitch points (>1) for Amplitude Modulation.')
        return render
    gain = 5 ** (1e-4 * np.clip(a_flag, -100, 100) * np.gradient(pitch_render, thop))
    t_audio = np.linspace(new_start, new_end, num=len(render), endpoint=False)
    return render * np.interp(t_audio, t, gain, left=gain[0], right=gain[-1])


def _to_rate(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return x
    g = np.gcd(fs_in, fs_out)
    return resample_poly(x, fs_out // g, fs_in // g)


def synthesize(p: LLSMParams) -> np.ndarray:
    """設定の ``synth_backend`` で合成する。"""
    cfg = KURE_CONFIG
    fs = cfg.sample_rate
    if cfg.synth_backend == 'llsm':
        return llsm.synthesize(p, fs, cfg.frame_period, seed=cfg.synth_seed)
    if cfg.synth_backend != 'wavehax':
        raise ValueError(f'unknown synth_backend {cfg.synth_backend!r}')
    voc = get_vocoder(cfg.wavehax_file)
    if (voc.sample_rate, voc.hop) != (fs, cfg.hop):
        raise ValueError(f'the model needs {voc.sample_rate} Hz / hop {voc.hop}')
    hmc, src = llsm.encode(p, fs, psdres_stats=True)
    return voc.synthesize(hmc, src, p.f0, seed=cfg.synth_seed)


# ---------------------------------------------------------------- resampler
class KureResampler(Resampler):
    """LLSM layer1 を使う ``Resampler``。設定は ``KURE_CONFIG`` を参照する。"""

    def __init__(  # 上流と同じ signature
        self,
        in_file: str | Path,
        out_file: str | Path,
        pitch: str,
        velocity: float,
        flags: str = '',
        offset: float = 0,
        length: float = 1000,
        consonant: float = 0,
        cutoff: float = 0,
        volume: float = 100,
        modulation: float = 0,
        tempo: str = '!100',
        pitch_string: str = 'AA',
        *,
        auto_render: bool = True,
    ) -> None:
        """上流の解析に加えて ``F`` / ``T`` を解析する (上流 ``__init__`` が render するので先に)。"""
        self.extra_flags = parse_extra_flags(flags)
        super().__init__(
            in_file, out_file, pitch, velocity, flags, offset, length, consonant, cutoff,
            volume, modulation, tempo, pitch_string, auto_render=auto_render,
        )  # fmt: skip

    def _cache_path(self) -> Path:
        cfg = KURE_CONFIG
        return self.in_file.with_name(
            f'{self.in_file.stem}_llsm_{cfg.sample_rate}_{cfg.frame_period:g}ms.npz'
        )

    def get_features(self) -> LLSMParams:  # 返り値の型が上流と異なる
        """LLSM 分析結果をキャッシュから読む (無ければ分析)。flag は ``resample`` で当てる。"""
        path = self._cache_path()
        force = self.flags.get('G', 0) != 0
        with cache_manager.get_lock(path):
            feats = cache_manager.load_features_cache(path, force, source_path=self.in_file)
            self._feature_cache_hit = feats is not None
            if feats is None:
                logging.info(f'{path.name} not found or forcing generation. Analyzing.')
                feats = cache_manager.save_features_cache(
                    path,
                    self.generate_features(path),
                    force_generate=force,
                    source_path=self.in_file,
                )
        return params_from_dict(feats)

    def generate_features(self, features_path: Path) -> dict[str, np.ndarray]:
        """原音を LLSM layer1 で分析する (F0 は Harvest、``llsm.analyze`` で refine)。"""
        cfg = KURE_CONFIG
        x = read_wav(self.in_file)
        self._input_samples = len(x)
        x = _to_rate(np.asarray(x, np.float64), CONFIG.sample_rate, cfg.sample_rate)
        f0, _ = pyworld.harvest(  # ty: ignore[missing-attribute]  # untyped C extension
            x,
            cfg.sample_rate,
            f0_floor=cfg.f0_floor,
            f0_ceil=cfg.f0_ceil,
            frame_period=cfg.frame_period,
        )
        params = llsm.analyze(x, f0, cfg.sample_rate, cfg.frame_period)
        return params_to_dict(params)

    def resample(self, features: LLSMParams) -> None:  # 引数の型が上流と異なる
        """時間の対応 → 伸縮 → flag → ピッチ → 合成 → 後処理 → 保存。"""
        if str(self.out_file).strip().lower() in _NULL_OUTPUTS:
            logging.info('Null output file. Skipping...')
            return
        self.out_file = Path(self.out_file)
        cfg = KURE_CONFIG
        fs, thop = cfg.sample_rate, cfg.thop

        tm = resample_timing(
            len(features.f0),
            thop_origin=thop,
            thop=thop,
            velocity=self.velocity,
            offset=self.offset,
            cutoff=self.cutoff,
            consonant=self.consonant,
            length=self.length,
            fill=cfg.fill,
            loop=bool(cfg.loop_mode) or self.flags.get('He', 0) != 0,
            frame_offset=0.0,
        )
        t_synth0 = time.perf_counter()
        p = stretch_frames(  # 過渡部の保持は子音部だけ (L2R)
            features,
            tm.src_pos,
            fs=fs,
            frame_period=cfg.frame_period,
            nfft=cfg.nfft,
            protect=tm.consonant,
        )
        t = np.arange(len(p.f0)) * thop
        pitch_render, f0_render = pitch_curve(
            self.pitchbend, self.pitch, self.flags, self.tempo, tm.new_start, t
        )
        pitch_ratio = np.where(p.f0 > 0, f0_render / np.maximum(p.f0, 1e-6), 1.0)
        flags = {**self.flags, **self.extra_flags}
        p = apply_flags(p, flags, fs=fs, nfft=cfg.nfft, pitch_ratio=pitch_ratio)
        p = shift_pitch(p, f0_render, fs=fs, nfft=cfg.nfft)
        wav = synthesize(p)
        cut_l = max(0, int(tm.new_start * fs))
        cut_r = max(cut_l + 1, int(tm.new_end * fs))
        render = wav[cut_l:cut_r]
        if len(render) < cut_r - cut_l:
            render = np.pad(render, (0, cut_r - cut_l - len(render)))
        self._synthesis_ms = (time.perf_counter() - t_synth0) * 1000.0
        t_post0 = time.perf_counter()

        a_flag = self.flags.get('A') or 0
        if a_flag != 0:
            render = amplitude_modulation(
                render, a_flag, pitch_render, t, thop, tm.new_start, tm.new_end
            )
        render = self._postprocess(_to_rate(render, fs, CONFIG.sample_rate))
        self._output_samples = len(render)
        save_wav(self.out_file, render)
        self._postprocess_ms = (time.perf_counter() - t_post0) * 1000.0

    def _postprocess(self, render: np.ndarray) -> np.ndarray:
        """HG (growl)、P (loudness)、音量とピーク制限。上流 resample() 616-646 行と同じ。"""
        cfg, sr = KURE_CONFIG, CONFIG.sample_rate
        render = np.asarray(render, np.float32)
        hg = self.flags.get('HG')
        if hg is not None and hg > 0:
            render = growl(render, sr, frequency=80.0, strength=float(np.clip(hg, 0, 100)) / 100.0)
        if cfg.wave_norm and 'P' in self.flags:
            p_strength = self.flags['P']
            if p_strength is None:
                render = loudness_norm(render, sr, peak=-1, loudness=-16.0, block_size=0.400)
            elif p_strength > 0:
                render = loudness_norm(
                    render, sr, peak=-1, loudness=-16.0, block_size=0.400, strength=p_strength
                )
        volume = self.volume / 100.0
        peak = _peak_abs(render) * abs(volume)
        gain = (
            (volume * cfg.peak_limit) / peak if peak > cfg.peak_limit and peak > 1e-8 else volume
        )
        return (render * np.float32(gain)).astype(np.float32, copy=False)
