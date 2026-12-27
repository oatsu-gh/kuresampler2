"""kuresampler2: hifisampler に LLSM layer1 の分析・伸縮・合成を足す拡張パッケージ。"""

import os

# config の import より前に設定する。PyTorch を使わないので読み込まない
os.environ.setdefault('HIFISAMPLER_NO_TORCH', '1')
