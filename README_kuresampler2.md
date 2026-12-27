# kuresampler2

hifisampler の fork。上流の処理は変えず、`kuresampler2/` パッケージで LLSM layer1 の分析・伸縮・合成を足す。設計は [Plan.md](Plan.md)。

## 使い方

```bash
pip install -r requirements.txt -r requirements-kuresampler2.txt
python kuresampler2_server.py  # hifiserver.py の代わり (引数は同じ)
```

設定は `kuresampler2/config.py` の `KureConfig` (`sample_rate`, `frame_period`, `nfft`, `synth_backend` 等)。

### wavehax で合成する

既定の `synth_backend = 'llsm'` は libllsm2 の直接合成。`'wavehax'` にすると、学習済みの wavehax (ONNX) で合成する。
wavehax のパッケージは要らない。

1. oatsu-gh/wavehax で学習済みの重みを変換する (再学習は不要、約 10 秒):
   `wavehax-export-onnx <checkpoint> model.onnx --stats <scaler.joblib>`
2. `models/wavehax/model.onnx` に置く (場所は `wavehax_path`)。

V/UV が 0/1 のモデルと有声度 (0〜1) のモデルは、ONNX の metadata で見分けて `vocoder.py` のクラスを選ぶ。
有声度のモデルは、分析側が有声度を出すまでは `KureResampler` から使えない (エラーになる)。

## 構成

- `kuresampler2/resampler.py`: `KureResampler(Resampler)`。`get_features` / `generate_features` / `resample` を override。
- `kuresampler2/timing.py`: 上流 `resample()` の時間の対応 (vel/offset/cutoff/loop/fill) を純関数にしたもの。
- `kuresampler2/vocoder.py`: wavehax (ONNX) による合成。励起 (倍音の波形) は numpy で作る。
- `kuresampler2/patch.py`: `backend.server.Resampler` を差し替える (唯一の monkeypatch)。
- `util/lazy_torch.py`: PyTorch を使うときだけ読み込む (LLSM と wavehax の処理では読み込まない)。
- 分析キャッシュ: 原音の横に `<stem>_llsm_<rate>_<period>ms.npz`。

## テスト

```bash
python -m pytest tests/test_kure_*.py
```

上流を merge した後は `tests/test_kure_upstream_contract.py` を実行し、失敗したらコピー部分を見直す。

## ライセンス

全体は GPL-3.0。上流由来の部分は Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE))。
