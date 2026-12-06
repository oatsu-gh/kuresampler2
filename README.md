# kuresampler2

WORLD と ニューラルボコーダーを利用した UTAU エンジンです。自然なクロスフェードと高品質な出音の両立を目指します。

[EN README](https://github.com/oatsu-gh/kuresampler/blob/main/README_EN.md)

## コンセプト

- [libllsm2 (Sleepwalking)](https://github.com/Sleepwalking/libllsm2) の特徴量を使用することで、mel や WORLD よりも高品質化を図る。
- [hifisampler (openhamachi)](https://github.com/openhachimi/hifisampler/) を fork してベース設計にすることで、OpenUtau での安定動作を図る。
- [L2R](https://github.com/bullets1234/libllsm2) を参考にして、llsm2 layer1 の高品質な伸縮を図る。
- wavehax をボコーダーとして採用することで、自然な音声出力をはかる。

## 使い方

(準備中)

## エンジン比較

| Engine   | Vocoder Model | Description                                              | Characteristic                                                       | Training Dataset                                 | License or Terms                                                     | Requires notation ? |
| -------- | ------------- | -------------------------------------------------------- | -------------------------------------------------------------------- | ------------------------------------------------ | -------------------------------------------------------------------- | ------------------- |
| (準備中) | (準備中)      | 「ENUNU蠱毒企画 歌唱データベース」を学習したモデルです。 | 低～高音域の男声・女声両方の幅広い声質に適します。                   | https://github.com/oatsu-gh/enunu_kodoku_singing | https://github.com/oatsu-gh/enunu_kodoku_singing/blob/main/README.md | NO                  |
| (準備中) | (準備中)      | 「波音リツ 歌声データベース」を学習したモデルです。      | 低中～高音域の女声に適します。音域によらず一貫した声質が得られます。 | private                                          | https://www.canon-voice.com/terms/                                   | NO                  |

```
 　　　＿＿＿
 　 .//⌒＿＿＿ ＼　　+　　　　。　　　　　+　　　　。　　　　　＊　 　　　。
 　//_／　　 ＼＼　＼ 　　　　+　　　　。　　　　　+　　　　。　　　　　＊　 　　　。
　　　　　　 　 ＼＼　＼
　　＊　　　 +　 ((　　|　　　 イヤッッホォォォオオォオウ！
　　　　　　 　　 |　　∩
　　　+　　　。　 | 　| |　＊　 　　　+　　　　。　　　　　+　　　。　+
　　　　　　　 　 | 　| |
　　　　　　　　  | 　/ |  ._　 +　　　　。　　　　　+　　　　+　　　　　＊
　　　　　＼￣￣ ~/　 　/~￣.＼
　 　　　 ||＼ 　~^~^~^~　 　　＼　　　　+　　　　。　　　　　+　　　　+　　　　　＊
　 　　 　||＼||￣￣￣￣￣￣￣||￣　　　　　　　　　　　　　　それがＶＩＰクオリティ
　 　　 　||　||￣￣￣￣￣￣￣||　　　　　　　　　　　　　https://hebi.5ch.net/news4vip/

```

## 特徴

### 長所と短所

- resampler のみで使用する場合
  - 長所：パラメトリック歌声合成のわりに自然な声が得られる。
  - 短所：一般的なUTAUエンジンに比べてレンダリングが遅い。
- resampler と wavtool 両方で使用する場合 (未実装)
  - 長所：パラメトリック音声合成のわりに自然な声が得られる。
  - 長所：原音の音階が異なるクロスフェードでも、比較的自然な合成ができる。
  - 短所：一般的なUTAUエンジンに比べてレンダリングが遅い。

### ボコーダーモデルのつくりかた / How to make your vocoder model

- wavファイルを用意すれば nnsvs で wavhax ボコーダーモデルを自作可能です。

### フラグ / Flags

- `B`, `g`, `e`, `l` 以外は動作未検証です。
- デフォルトの伸縮方法はストレッチ式 ( `e` ) です。ループ式に変更したい場合はループフラグ ( `l` ) を使用してください。

| flag       | range | default       | description                                                                    |
| ---------- | ----- | ------------- | ------------------------------------------------------------------------------ |
| e (準備中) | -     | default: True | wav の伸縮方法。通常はループ方式で、このフラグを設定するとストレッチ式になる。 |

## 更新履歴

