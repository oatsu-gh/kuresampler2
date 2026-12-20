# kuresampler2

hifisampler の fork。上流のファイルは変えず、`kuresampler2/` パッケージで LLSM layer1 の分析・伸縮・合成を足す。設計は [Plan.md](Plan.md)。

## 使い方

```bash
pip install -r requirements.txt -r requirements-kuresampler2.txt
python kuresampler2_server.py  # hifiserver.py の代わり (引数は同じ)
```

設定は `kuresampler2/config.py` の `KureConfig` (`sample_rate`, `frame_period`, `nfft`, `synth_backend` 等)。

## 構成

- `kuresampler2/resampler.py`: `KureResampler(Resampler)`。`get_features` / `generate_features` / `resample` を override。
- `kuresampler2/timing.py`: 上流 `resample()` の時間の対応 (vel/offset/cutoff/loop/fill) を純関数にしたもの。
- `kuresampler2/patch.py`: `backend.server.Resampler` を差し替える (唯一の monkeypatch)。
- 分析キャッシュ: 原音の横に `<stem>_llsm_<rate>_<period>ms.npz`。

## テスト

```bash
python -m pytest tests/test_kure_*.py
```

上流を merge した後は `tests/test_kure_upstream_contract.py` を実行し、失敗したらコピー部分を見直す。

## ライセンス

全体は GPL-3.0。上流由来の部分は Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE))。
