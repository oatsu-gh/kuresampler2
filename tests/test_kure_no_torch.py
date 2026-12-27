"""LLSM と wavehax (ONNX) の処理が PyTorch を読み込まない。"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = """
import sys
from pathlib import Path

import kuresampler2_server  # 起動時と同じ順
from backend import server
from kuresampler2 import patch
from kuresampler2.config import KURE_CONFIG
from kuresampler2.resampler import KureResampler
from test_kure_utau_notes import OTO, _source_wav

patch.apply()
src, out = Path(sys.argv[1]) / 'ka.wav', Path(sys.argv[1]) / 'out.wav'
_source_wav(src)
for backend in ('llsm', 'wavehax'):
    if backend == 'wavehax' and not KURE_CONFIG.wavehax_file.is_file():
        continue
    KURE_CONFIG.synth_backend = backend
    server.Resampler(str(src), str(out), 'A3', 100, 'g-5Hb120A20P50HG30', OTO['offset'], 500,
                     OTO['consonant'], OTO['cutoff'], 100, 0, '!120', 'AA')
    assert out.stat().st_size > 1000
    out.unlink()
assert 'torch' not in sys.modules
"""


def test_no_torch(tmp_path: Path) -> None:
    """別プロセスで 1 ノートを鳴らしても torch が読み込まれない。"""
    env = {'PYTHONPATH': f'{ROOT}:{ROOT / "tests"}', 'PATH': ''}
    r = subprocess.run(
        [sys.executable, '-c', CODE, str(tmp_path)],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
