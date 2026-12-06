# Plan: kuresampler2 — hifisampler の fork に、上流のファイルを変えない拡張パッケージを足す

## Context

- 決定 A に従い、hifisampler (openhachimi、Apache-2.0) を fork して kuresampler2 を作る。上流の更新を取り込み続けるため、上流のファイルは変えない。独自部分は、新しいパッケージ `kuresampler2/` の class 継承で当てる (monkeypatch は、他に方法がない 1 か所だけ)。
- 独自部分は次の 3 つ。
  - llsm2 の layer1 I/O
  - L2R を参考にした layer1 上の伸縮と flag
  - wavehax による合成

## 上流の調査結果 (main 9bd0dfc、2026-12-02)

- `Resampler.resample()` (`backend/resampler.py:323-650`) は 1 つの大きな関数になっている。
  - 時間の対応の計算、伸縮 (ローカル関数 `stretch` と線形補間)、ピッチ、vocal fry (mel を直接加工)、vocoder 呼び出し、後処理が直書きされている。
  - 関数単位では差し替えられないので、**前回の案「特徴量を mel として流す」は撤回し、`resample` を丸ごと override する。**
  - 上流が変わったことは、contract test で検知する (下記)。

## 1. hifisampler から流用するもの (上流ファイルは無変更)

| 機能                                                 | 上流ファイル                                                                 | 使い方                                                 |
| ---------------------------------------------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------ |
| HTTP サーバー、引数の分割、Wine パス、スレッドプール | `backend/server.py`                                                          | そのまま使う (Resampler だけ差し替え)                  |
| クライアント、起動                                   | `hifiserver.py`, `launch_server.py`                                          | そのまま使う                                           |
| UTAU 引数の解釈、flag の解析                         | `Resampler.__init__`, `util/parse_utau.py`                                   | 継承してそのまま使う                                   |
| ピッチベンドの復号、音名と Hz の変換                 | `util/parse_utau.py` (`pitch_string_to_cents`, `midi_to_hz`, `note_to_midi`) | import する                                            |
| render の流れと統計                                  | `Resampler.render()`, `backend/stats.py`                                     | 継承してそのまま使う                                   |
| キャッシュのロックと保存                             | `util/cache_manager.py`                                                      | import する (npz に任意キーを保存できるか要確認)       |
| wav の入出力、ラウドネス正規化 (P)、ピーク           | `util/audio.py` (`read_wav`, `save_wav`, `loudness_norm`, `_peak_abs`)       | import する                                            |
| growl (HG、波形段)                                   | `util/growl.py`                                                              | import する                                            |
| 時間の対応の計算 (vel/offset/cutoff/con/loop/fill)   | `resample()` 336-463 行                                                      | **コピーして** `timing.py` の純関数にする (出典を明記) |
| ピッチ曲線 (Akima)、A flag                           | `resample()` 478-497, 586-611 行                                             | 同上 (`resampler.py` 内)                               |

使わないもの:

- HN-SEP: `hnsep/`, `util/hnsep.py`
- mel と vocoder: `util/nsf_hifigan.py`, `util/wav2mel.py`, `util/onnx_dsp.py`
- vocal fry: `util/vocal_fry.py`。mel が前提なので、override した `resample` からは呼ばない。
- tension 系: `util/audio.py` の `pre_emphasis_base_tension` 等

## 2. hifisampler に対して上書きする class と関数

方針: 継承と import で済む箇所は継承と import にする。monkeypatch は、上流の構造上それ以外に方法がない 1 か所だけにする。

| 対象                               | 方法                                      | 理由と内容                                                                                                                                                                                       |
| ---------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `backend.resampler.Resampler`      | **継承** `KureResampler(Resampler)`       | `get_features` (llsm 用のキャッシュキー)、`generate_features` (llsm の分析と layer1 flag)、`resample` (丸ごと) を override する。`__init__` と `render` は継承する                               |
| `config.Config`                    | **継承** `KureConfig(Config)` (dataclass) | llsm と wavehax の設定を追加する。kuresampler2 側のコードは `KURE_CONFIG` だけを参照する。上流の `CONFIG` は server が使う項目 (max_workers 等) のためだけに残す。`config.CONFIG` は書き換えない |
| `backend.models.initialize_models` | **呼ばない** (patch しない)               | 上流の `models.*` を使うのは `resample` だけで、これは override する。自前の `kuresampler2/models.py` で wavehax を読み込む                                                                      |
| `hifiserver.py` の `__main__`      | **import して再構成**                     | `parse_server_cli_args`、`apply_managed_runtime_config`、`write_locator_beacon`、`get_lock_file_path` を import し、`kuresampler2_server.py` で同じ流れ (約 20 行) を組む                        |
| `backend.server.Resampler`         | **monkeypatch (唯一)**                    | `handle` 内の `partial(Resampler, …)` が module global を参照するので、継承では差し替えられない。server.py をコピーすると追従が重くなるので、1 行の patch のほうが保守しやすい                   |

- **contract test** (`tests/test_upstream_contract.py`)
  - 上の差し替え点が存在し、signature が変わっていないことを確認する。
  - `inspect.getsource(Resampler.resample)` と、コピーした範囲のハッシュを記録しておき、変わっていたら fail させる。上流を merge した後で、コピー部分を見直すきっかけにする。

## 3. L2R を参考にする機能と作成予定のファイル

L2R のパス: `csharp/samples/UtauEngine_NewGen/`

| kuresampler2 のファイル (見積もり行数) | 機能                                                                                                               | 参考にする L2R のファイル                                                                                                                                                         |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `stretch.py` (~500)                    | layer1 フレーム補間 (Akima、dB 包絡、log Rd、位相の円環補間、V/UV の等パワーフェード)、NM 補間、過渡部の最近傍保持 | `Llsm/FrameInterpolator.cs`, `FrameInterpolatorNm.cs`, `SpectralInterpolation.cs`, `TransientDetector.cs`, `VsphseSmoother.cs`                                                    |
| `noise_texture.py` (~250)              | 伸長部の雑音テクスチャ転写 (PSDRES が固まらないようにする)                                                         | `Llsm/NoiseTextureTransfer.cs`, `DeterministicNoise.cs`                                                                                                                           |
| `pitch.py` (~200)                      | ピッチ変更時の nhar 更新と包絡の補償                                                                               | `Synthesis/StandardSynthesizer.cs:183-295`, `Llsm/PhaseConsistentF0.cs`                                                                                                           |
| `flags.py` (~400)                      | layer1 flag: B/Hb/Hv (息、調波ゲイン)、g (VTMAGN の周波数伸縮)、F (formant follow)、Ht (Rd)、tilt/HNR              | `Effects/BreathinessEffect.cs`, `GenderEffect.cs`, `FormantFollowEffect.cs`, `HnrEffect.cs`, `SpectralTiltEffect.cs`, `VoiceQualityCurveEffect.cs`, `Cli/FlagSet.cs` (名前の対応) |

移植しないもの:

- 分析: `nnsvs.llsm` を使う。
- 合成: wavehax、debug 用は pyllsm2。
- PostProcessor、WavIo、PitchBendDecoder: 上流の hifisampler を使う。
- F0Stabilizer、MicroProsody: 後回し。

L2R 由来のファイルには、出典と GPL-3 をヘッダーに明記する。

## 4. kuresampler2 独自のファイル (L2R、上流以外)

| ファイル (見積もり行数)                                             | 内容                                                                                                                  |
| ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `kuresampler2/config.py` (~60)                                      | `KureConfig(Config)` と `KURE_CONFIG`。wavehax と llsm の設定 (hop と NFFT は引数化)                                  |
| `kuresampler2/models.py` (~60)                                      | wavehax の読み込みと warmup                                                                                           |
| `kuresampler2/patch.py` (~20)                                       | `apply()`: `backend.server.Resampler = KureResampler` のみ                                                            |
| `kuresampler2/features.py` (~120)                                   | `nnsvs.llsm` の analyze/encode のラッパー、npz キャッシュ                                                             |
| `kuresampler2/timing.py` (~120)                                     | 上流から移した時間の対応の計算 (純関数で、出力フレームごとの原音時刻を返す)                                           |
| `kuresampler2/vocoder.py` (~150)                                    | wavehax (aux=[hmc, src]、f0 は無声 0) と、llsm の decode + 合成 (debug)                                               |
| `kuresampler2/resampler.py` (~200)                                  | `KureResampler`                                                                                                       |
| `kuresampler2_server.py` (~50)                                      | hifiserver の helper を import → lock → `kuresampler2.models.initialize()` → `patch.apply()` → `backend.server.run()` |
| `tests/` (~300)                                                     | contract test、timing が上流と一致するか、stretch の単体テスト、分析 → 合成の smoke test                              |
| `requirements-kuresampler2.txt`、`NOTICE`、`README_kuresampler2.md` | 依存 (nnsvs、pyllsm2、wavehax)、ライセンスの表記                                                                      |

合計は約 2,300 行。

## リポジトリ運用

- fork と clone は済んでいる (user が実施、`kuresampler2/`、origin のみ)。
- Claude: remote `upstream` (openhachimi/hifisampler) を追加し、root の .gitignore と ty root に追加する。
  - trunk は `main`。作業は `claude/<topic>` ブランチで行う。
  - README.md の未 commit の変更は user のものなので、触らない。
- この plan を `kuresampler2/Plan.md` に転記する。
- 上流への追従: `git merge upstream/main` の後で contract test を実行する。
- ライセンス:
  - 配布物全体は GPL-3 (pyllsm2 と L2R 由来のコードのため)。
  - 上流の Apache-2.0 の LICENSE は残す。
- ruff と ty は `kuresampler2/` と `tests/` だけを対象にする。

## 実装の時期

nnsvs と wavehax の本学習が終わるまでは、hop size と、nnsvs の特徴量の構成 (encode の次元) が決まらない。そのため、それらに依存しない部分だけを先に実装する。

| 時期                            | 対象                                                                                                                                                                                                                                       |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **今すぐ実装してよい** (承認後) | Plan.md の転記、upstream remote、`.gitignore` と ty root。`timing.py` (上流のコピー、特徴量に依存しない)、`patch.py`、`kuresampler2_server.py`、`KureConfig` の骨組み、contract test、timing と上流の一致テスト、`requirements` / `NOTICE` |
| **保留: 本学習の後**            | `features.py` (encode)、`vocoder.py`、`models.py` (wavehax)、`KureResampler.resample` の合成部分、分析 → 合成の smoke test                                                                                                                 |
| **今すぐ: layer1 の DSP**       | `stretch.py`、`pitch.py`、`noise_texture.py`、`flags.py`。hop と NFFT は config または引数で指定する (固定値にしない)。テストは pyllsm2 の合成 (debug 経路) で行う                                                                         |

## 段取り (本学習の後)

1. `features.py`、`vocoder.py`、`models.py` を作り、`KureResampler` を線形補間の仮実装で通す。原音の分析 → 合成と、UTAU の 1 ノートを鳴らす。
2. `stretch.py` と `pitch.py` (L2R 移植)。線形補間の版と聞き比べる。
3. `noise_texture.py` と `flags.py`。
4. wavtool: 方式 1 (既存の wavtool) と方式 2 (`<out>.llsm.npz` を出し、自前の wavtool で特徴量をクロスフェード)。
5. 上流の hifisampler、v1 アーカイブ、L2R と聞き比べる。

## 確認方法

- UTAU ノートのテストは、最低限次の 3 パターン (resampler の出力を wavtool で結合し、長さ、無音、クリップ、つなぎ目を確認する)。
  1. 1 ノート
  2. 3 ノートの 1 フレーズ
  3. 3 ノート + 4 ノートの 2 フレーズ (休符をはさむ)

- pytest: contract test と、timing が上流と一致するか (同じ UTAU 引数で、上流の `resample` 内の値と比較)。
- UST 1 曲をレンダリングし、上流の hifisampler、v1 アーカイブ、L2R と聞き比べる。
