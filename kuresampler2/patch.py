"""上流 server の Resampler を差し替える唯一の monkeypatch。

``backend.server.handle_post`` は module global の ``Resampler`` を ``partial`` で呼ぶため、
継承では差し替えられない。
"""

import backend.server

from kuresampler2.resampler import KureResampler


def apply() -> None:
    """``backend.server.Resampler`` を ``KureResampler`` に差し替える。"""
    backend.server.Resampler = KureResampler  # ty: ignore[invalid-assignment]  # 意図的な差し替え
