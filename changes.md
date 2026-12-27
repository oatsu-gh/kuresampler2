# changes

本家 hifisampler との差分の記録。

- 比較元: openhachimi/hifisampler `9bd0dfc`
- 比較先: kuresampler2 `claude/initial` `3f1ce14`

## 上流ファイル

処理は変更していない。`import torch` だけを `from util.lazy_torch import torch` に替え、使うときに読み込むようにした
(`config.py`, `backend/{models,resampler}.py`, `util/{audio,cache_manager,model_loader,wav2mel}.py`)。
`config.py` は、環境変数 `HIFISAMPLER_NO_TORCH` があるとき (`kuresampler2` が設定する) device の判定も省く。
衝突したときは、上流の版を採ってから import の行を同じように替えればよい。

ほかに変更したのは README の整理 (`README.md` の差し替え、`README_zh_cn.md` → `README_hifisampler_zh_cn.md`) と `.gitattributes` のみ。
`pyproject.toml` / `uv.lock` / `.python-version` は `uv sync` で test 環境を作れるよう変更 (Python 3.14、追加依存と ../nnsvs ../pyllsm2 ../PyWavTool の editable 指定、dev group、build-constraint setuptools<81)。
上流の変更は `tests/test_kure_upstream_contract.py` で検知する (コピー範囲の hash、signature、patch 点)。

## 追加ファイル

| ファイル | 役割 | ライセンス |
| --- | --- | --- |
| `kuresampler2/config.py` | `KureConfig(Config)`: LLSM 用の rate / frame_period / nfft / seed | GPL-3 |
| `kuresampler2/resampler.py` | `KureResampler(Resampler)`: 分析・伸縮・flag・ピッチ・合成 | GPL-3 (一部 Apache-2.0 由来) |
| `kuresampler2/timing.py` | 上流 `resample()` の時間対応を純関数化、子音部マスク | GPL-3 (Apache-2.0 由来) |
| `kuresampler2/stretch.py` | layer1 フレーム補間 (Akima、V/UV フェード、過渡保持) | GPL-3 (L2R 由来) |
| `kuresampler2/noise_texture.py` | 伸長部のノイズテクスチャ転写 | GPL-3 (L2R 由来) |
| `kuresampler2/pitch.py` | layer1 のピッチシフト (vt 補償、psi 拡張) | GPL-3 (L2R 由来) |
| `kuresampler2/flags.py` | UTAU flag の layer1 処理、F / T の解析 | GPL-3 (L2R 由来) |
| `kuresampler2/layer1_utils.py` | 共通の補間・ノイズ関数 | GPL-3 (L2R 由来) |
| `kuresampler2/vocoder.py` | wavehax (ONNX) の合成。0/1 の V/UV と有声度をクラスで分ける | GPL-3 (励起は wavehax、MIT 由来) |
| `util/lazy_torch.py` | PyTorch を最初に使うときに読み込む | GPL-3 |
| `kuresampler2/patch.py` | `backend.server.Resampler` の差し替え | GPL-3 |
| `kuresampler2_server.py` | `hifiserver.py` の代わりの起動スクリプト | GPL-3 |
| `tests/test_kure_*.py`, `tests/test_{stretch,pitch,noise_texture,flags,vocoder}.py` | 契約・timing 一致・UTAU ノート列・layer1 のテスト | GPL-3 |
| `requirements-kuresampler2.txt`, `NOTICE`, `README_kuresampler2.md`, `Plan.md` | 依存・ライセンス表記・説明・設計 | - |

## 上流への介入点

| 変更 | commit | 影響 |
| --- | --- | --- |
| 継承: `KureResampler(Resampler)`。`__init__` (F/T 追加解析のみ)、`get_features` / `generate_features` / `resample` を override。`render` は上流のまま | `de5cf92`, `3f1ce14` | 上流の引数解析・統計をそのまま使う |
| monkeypatch 1 か所: `backend.server.Resampler = KureResampler` (`patch.py`) | `de5cf92` | server は上流のまま。HiFi-GAN / HN-SEP は読み込まない |

## 上流と挙動が違う点

| 変更 | commit | 影響 |
| --- | --- | --- |
| ⚠ 合成器: mel + HiFi-GAN → LLSM layer1 (pyllsm2)。HN-SEP 不使用 | `de5cf92` | 音質・処理時間が別物 |
| ⚠ 内部 48 kHz / 5 ms で分析・合成し、入出力は `CONFIG.sample_rate` に `resample_poly` | `de5cf92` | 上流の hop / mel 設定は効かない |
| ⚠ 合成が要求長より短いとき 0 埋め (上流は短い wav を出す) | `de5cf92` | 出力長が常に要求どおり |
| ⚠ 分析キャッシュは flag 適用前 (`<stem>_llsm_48000_5ms.npz`)。上流は flag ごと (`_Hb.._Hv..`) | `de5cf92` | flag を変えても再分析しない |
| ⚠ flag は伸縮後の出力フレームに適用 (上流は特徴量生成時) | `3f1ce14` | B の揺らぎ等が出力時刻基準 |
| ⚠ Hb / Hv / Ht / Hr / g を layer1 で近似 (`flags.py` の表)。Ho は未対応 | `7ea4a7d` | 効き方が上流と違う |
| ⚠ B / D (上流は解析のみで未使用) に L2R の意味 (breathiness / HNR) を割り当て | `7ea4a7d` | 上流では無効だった flag が効く |
| ⚠ L2R flag `F` (0..100, 既定 100) / `T` (-12..12) を追加。上流 `flag_re` は F / T を拾わない | `3f1ce14` | 既存 flag と共存 |
| ⚠ F の向きは L2R と逆: F100 = フォルマントがピッチに追従、F0 = llsm の包絡を維持 | `3f1ce14` | 既定 F100 で全ノートに処理が入る (ピッチ比 5 % 未満は除く) |
| ⚠ 過渡部 (vt の spectral flux) の最近傍保持は子音部 (原音の con より前) だけ (L2R 踏襲) | `3634581`, `3f1ce14` | 母音伸長部は常に補間 |
| ⚠ B の雑音ゲインは psd だけに掛ける (L2R は edc にも掛ける)。libllsm2 は雑音を psd で白色化し直すので edc はレベルに効かず、eenv の変調が浅くなるだけ | `f50d0d0` | B での雑音の変調の深さが変わらない |
| ⚠ 雑音テクスチャ転写 (`stretch_frames(noise_texture=True)`、L2R `t`) 後、転写フレームの雑音パワー (psd + psdres、±75 ms) を補間結果に合わせる (L2R はしない)。L2R は PSD 残差 clamp とテクスチャ/傾向の非相関化で平均 -0.7 dB、最大 -5 dB 下がる | `d9e4bdd` | テクスチャ転写で雑音レベルが変わらない |
| ⚠ vocal fry (`auto_vocal_fry`) は無効 | `de5cf92` | 上流の自動 fry が掛からない |
| HG / P / A / t / 音量・ピーク制限は上流の処理を移植 | `de5cf92` | 上流と同じ |

## L2R 由来部分 (GPL-3)

`stretch.py`, `noise_texture.py`, `pitch.py`, `flags.py`, `layer1_utils.py` は L2R (`csharp/samples/UtauEngine_NewGen/`) の C# 実装の移植。各ファイルの docstring に元ファイルを記載。
