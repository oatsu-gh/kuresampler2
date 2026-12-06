"""上流 (hifisampler) の差し替え点とコピー元の変化を検知する contract test。

失敗したら上流の変更を読み、kuresampler2 側 (timing.py, resampler.py, kuresampler2_server.py)
を見直してから、ここの固定値を更新すること。
"""

import hashlib
import inspect
from pathlib import Path

import backend.server
import hifiserver
from backend.resampler import Resampler

ROOT = Path(__file__).resolve().parents[1]

# (開始行, 終了行): sha256 先頭 16 桁。行番号は upstream 9bd0dfc の backend/resampler.py
COPIED_RANGES = {
    (336, 463): 'f97bb24c94b6309d',  # 時間の対応 → kuresampler2/timing.py
    (478, 497): '1b8ed8d0018f1ce9',  # ピッチ曲線 → resampler.pitch_curve
    (586, 611): '882dd835b439ce9a',  # A flag → resampler.amplitude_modulation
    (613, 646): '0237cc696f91a546',  # 後処理 → KureResampler._postprocess
}
RESAMPLE_HASH = 'c7baab574771a725'


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def test_resample_source_unchanged() -> None:
    """``Resampler.resample`` 全体が変わっていない。"""
    actual = _sha(inspect.getsource(Resampler.resample))
    assert actual == RESAMPLE_HASH, (
        f'upstream Resampler.resample changed ({actual}); '
        'review kuresampler2/timing.py and kuresampler2/resampler.py, then update the hash.'
    )


def test_copied_ranges_unchanged() -> None:
    """コピーした範囲が変わっていない (行がずれた場合も fail する)。"""
    lines = (ROOT / 'backend' / 'resampler.py').read_text(encoding='utf-8').splitlines()
    for (a, b), expected in COPIED_RANGES.items():
        actual = _sha('\n'.join(lines[a - 1 : b]))
        assert actual == expected, (
            f'backend/resampler.py lines {a}-{b} changed ({actual}); '
            'review the copied code in kuresampler2/ and update COPIED_RANGES.'
        )


def test_resampler_signatures() -> None:
    """継承・override する method の signature が変わっていない。"""
    sig = {
        n: str(inspect.signature(getattr(Resampler, n)))
        for n in ('render', 'get_features', 'generate_features', 'resample')
    }
    assert sig == {
        'render': '(self)',
        'get_features': '(self)',
        'generate_features': '(self, features_path)',
        'resample': '(self, features)',
    }
    params = list(inspect.signature(Resampler.__init__).parameters)
    assert params == [
        'self', 'in_file', 'out_file', 'pitch', 'velocity', 'flags', 'offset', 'length',
        'consonant', 'cutoff', 'volume', 'modulation', 'tempo', 'pitch_string', 'auto_render',
    ]  # fmt: skip
    render_src = inspect.getsource(Resampler.render)
    assert 'self.get_features()' in render_src
    assert 'self.resample(features)' in render_src


def test_server_patch_point() -> None:
    """Server が module global の ``Resampler`` を ``partial`` で呼んでいる (patch.py の前提)。"""
    assert hasattr(backend.server, 'Resampler')
    assert 'partial(Resampler, *sliced)' in inspect.getsource(backend.server.handle_post)
    assert list(inspect.signature(backend.server.run).parameters) == ['port', 'host']


def test_hifiserver_helpers() -> None:
    """kuresampler2_server.py が import する helper の signature。"""
    sigs = {
        n: list(inspect.signature(getattr(hifiserver, n)).parameters)
        for n in (
            'parse_server_cli_args',
            'apply_managed_runtime_config',
            'write_locator_beacon',
            'get_lock_file_path',
        )
    }
    assert sigs == {
        'parse_server_cli_args': ['argv'],
        'apply_managed_runtime_config': ['config_obj', 'managed', 'idle_timeout'],
        'write_locator_beacon': ['port', 'python_exe', 'managed'],
        'get_lock_file_path': ['port'],
    }


def test_patch_apply() -> None:
    """``patch.apply()`` で server の Resampler が差し替わる。"""
    from kuresampler2.resampler import KureResampler

    from kuresampler2 import patch

    orig = backend.server.Resampler
    try:
        patch.apply()
        assert backend.server.Resampler is KureResampler
    finally:
        backend.server.Resampler = orig
