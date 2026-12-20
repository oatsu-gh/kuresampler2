"""UTAU 引数から、出力フレームごとの原音フレーム位置を計算する純関数。

出典: openhachimi/hifisampler (Apache-2.0) commit 9bd0dfc
``backend/resampler.py`` の ``Resampler.resample()`` 336-463 行 (時間の対応、loop/He、fill、cut)。
上流では mel を直接伸縮しているが、ここでは「出力フレーム j が原音の何フレーム目か」
(小数) だけを返し、特徴量の補間は呼び出し側に任せる。
変更点:
- hop は引数で受け取る (``CONFIG`` を参照しない)。
- loop (reflect pad) 後のフレーム位置を、元の原音のフレーム位置に戻して返す。
- フレーム時刻のずれ ``frame_offset`` を引数にする (上流の mel は 0.5、LLSM は 0)。
上流の変更は ``tests/test_kure_upstream_contract.py`` で検知する。
"""

import dataclasses

import numpy as np


@dataclasses.dataclass
class Timing:
    """``resample_timing`` の結果。時刻は秒、フレーム位置は原音のフレーム番号 (小数)。"""

    src_pos: np.ndarray  # (n_out,) 出力フレームごとの原音フレーム位置
    consonant: np.ndarray  # (n_out,) bool, 原音の con より前 (子音部) の出力フレーム
    new_start: float  # 出力 wav 上のノート開始時刻
    new_end: float  # 出力 wav 上のノート終了時刻
    new_con: float  # 出力 wav 上の子音終了 (伸縮開始) 時刻
    vel: float
    start: float
    end: float
    con: float
    scaling_ratio: float
    stretched_n_frames: int
    cut_left_frames: int
    looped: bool


def _loop_index(con_frame: int, end_frame: int, pad: int, n_src: int) -> np.ndarray:
    """Loop 後のフレーム番号 → 元のフレーム番号の対応 (上流の reflect pad と同じ並び)。"""
    loop = np.pad(np.arange(con_frame, end_frame), (0, pad), mode='reflect')
    return np.concatenate((np.arange(min(con_frame, n_src)), loop))


def resample_timing(
    n_src: int,
    *,
    thop_origin: float,
    thop: float,
    velocity: float,
    offset: float,
    cutoff: float,
    consonant: float,
    length: float,
    fill: int,
    loop: bool,
    frame_offset: float = 0.5,
) -> Timing:
    """UTAU 引数 (ms と velocity) から時間の対応を計算する。

    Args:
        n_src: 原音のフレーム数。
        thop_origin: 原音のフレーム周期 (秒)。
        thop: 出力のフレーム周期 (秒)。
        velocity: 子音速度 (UTAU の velocity, 100 で等倍)。
        offset: 左ブランク (ms)。
        cutoff: 右ブランク (ms)。負なら offset からの長さ。
        consonant: 固定範囲 (ms)。
        length: 要求長 (ms)。
        fill: 前後に残す余白フレーム数 (上流の ``CONFIG.fill``)。
        loop: loop mode (上流の ``CONFIG.loop_mode`` または He flag)。
        frame_offset: フレーム i の時刻を ``(i + frame_offset) * hop`` とする。

    """
    t_area_origin = np.arange(n_src) * thop_origin + thop_origin * frame_offset
    total_time = t_area_origin[-1] + thop_origin / 2

    vel = float(np.exp2(1 - velocity / 100))
    start = offset / 1000
    cutoff_s = cutoff / 1000
    end = start - cutoff_s if cutoff < 0 else total_time - cutoff_s
    con = start + consonant / 1000

    length_req = length / 1000
    raw_stretch_length = end - con
    stretch_length = raw_stretch_length

    # loop: 上流は mel を reflect pad する。ここでは index の対応だけを作る
    index_map = np.arange(n_src)
    looped = False
    if loop and raw_stretch_length > 1e-6:
        con_frame = max(0, min(n_src - 1, int((con + thop_origin / 2) // thop_origin)))
        end_frame = max(con_frame + 1, min(n_src, int((end + thop_origin / 2) // thop_origin)))
        if end_frame - con_frame > 0:
            pad = int(max(1, length_req // thop_origin + 1))
            index_map = _loop_index(con_frame, end_frame, pad, n_src)
            stretch_length = pad * thop_origin
            t_area_origin = np.arange(len(index_map)) * thop_origin + thop_origin * frame_offset
            total_time = t_area_origin[-1] + thop_origin / 2
            looped = True

    if stretch_length <= 1e-6 or stretch_length >= length_req:
        scaling_ratio = 1.0
    else:
        scaling_ratio = length_req / stretch_length

    stretched_n_frames = max(
        1, int((con * vel + max(0.0, total_time - con) * scaling_ratio) // thop + 1)
    )
    stretched_t = np.arange(stretched_n_frames) * thop + thop * frame_offset

    start_left = (start * vel + thop / 2) // thop
    cut_left = start_left - fill if start_left > fill else 0
    end_right = stretched_n_frames - (length_req + con * vel + thop / 2) // thop
    cut_right = end_right - fill if end_right > fill else 0

    slice_start = max(0, int(cut_left))
    slice_end = max(slice_start + 1, int(stretched_n_frames - cut_right))
    sliced = stretched_t[slice_start:slice_end]
    if len(sliced) > 0:
        stretched_t = sliced
    else:
        cut_left = 0

    t_hi = (
        min(t_area_origin[-1], max(t_area_origin[0], max(start, end)))
        if raw_stretch_length <= 1e-6
        else t_area_origin[-1]
    )
    is_consonant = stretched_t < vel * con
    t_src = np.where(
        is_consonant,
        stretched_t / vel,
        con + (stretched_t - vel * con) / scaling_ratio,
    )
    t_src = np.clip(t_src, t_area_origin[0], t_hi)

    # loop 後のフレーム位置 → 元のフレーム位置 (reflect の隣接フレームは元でも隣接する)
    n_map = len(index_map)
    pos = np.clip((t_src - t_area_origin[0]) / thop_origin, 0.0, float(n_map - 1))
    idx0 = np.floor(pos).astype(np.intp)
    idx1 = np.minimum(idx0 + 1, n_map - 1)
    frac = pos - idx0
    src_pos = index_map[idx0] + (index_map[idx1] - index_map[idx0]) * frac

    new_start = start * vel - cut_left * thop
    new_end = (length_req + con * vel) - cut_left * thop
    return Timing(
        src_pos=src_pos.astype(np.float64),
        consonant=is_consonant,
        new_start=float(new_start),
        new_end=float(new_end),
        new_con=float(new_end - length_req),
        vel=vel,
        start=start,
        end=end,
        con=con,
        scaling_ratio=float(scaling_ratio),
        stretched_n_frames=stretched_n_frames,
        cut_left_frames=int(cut_left),
        looped=looped,
    )
