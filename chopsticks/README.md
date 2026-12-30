# 言葉で頼んだ豆を、ロボットの手が箸でつまむ

シミュレーション（MuJoCo）の5本指の手に練習用の箸を持たせ、英語で頼んだ豆を皿へ運ばせます。近づく動きと運んで放す動きは SmolVLA が作り、下ろしてつまむ約2.2秒は設計した制御が動かします。

## 結果（すべてシミュレーション、各60回、初めて使う場面で1回だけ測定）

| 「赤・緑・白の豆を」と頼む | 皿に置けた回数 |
|---|---:|
| 今の版 | **45** |
| 前の版 | 23 |
| 豆の真ん中へ動かすだけ | 15 |
| わざと違う色を伝える | 4 |

| 学習に出てこない頼み方（各20回） | 今の版 | 簡単なプログラム | でたらめに選んで合う回数 |
|---|---:|---:|---:|
| 色の言い換え（valentine-colored など） | 11 | 6 | 5.7 |
| 位置関係（leftmost など） | 11 | 6 | 4.8 |
| 「〜以外」（anything but ...） | 17 | 13 | 13.5 |
| 合計（60回） | **39** | 25 | 23.9 |

右端の列は豆を選ぶ所だけの計算で、つまむ・運ぶ失敗を含みません。2つの表は、場面も頼み方も違います。

## できていないこと
- 豆の位置は、別に学習した部品が SmolVLA の内部の特徴から読んで渡しています。この部品なしでは、言葉で豆を選べていません。
- 下ろしてつまむ所は、学習した動きではありません。箸は練習用の形で、片方は手に固定し、もう片方も支点で手につながっています。
- 実機や、違う机・違う形の豆では試していません。

## 動かし方
確認した環境は Linux、Python 3.13、CPU です。gcc と、画面なしで描画できる EGL が要ります。

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
bash run.sh demo green 1     # results/demo.mp4 ができる
```

| 命令 | 学習した重み | 内容 |
|---|---|---|
| `bash run.sh demo [red\|green\|white] [並びの番号]` | 不要 | **手本を作る、設計した制御**が豆を運ぶ。上の表の SmolVLA の結果ではない |
| `bash run.sh colors` | 必要 | 今の版と比べる相手を、使用済みの1つの並びで動かす（12回） |
| `bash run.sh wording` | 必要 | 学習に出てこない頼み方を、使用済みの2つの並びで動かす（12回） |

**学習した重みは、このフォルダに入っていません（配布もしていません）。** 必要なファイルと SHA-256 は `WEIGHTS.sha256` にあります。そのうち次の2つは配布元から取れます。
- `work/train_smoke/base/`：[lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base)、版 `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`
- `work/train_smoke/processor/`：[SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)、版 `4cde9d208e19519c36917aa170fffc7e381aa0ad`（設定と単語表だけ）

残りはこの課題で学習した重みで、ないと `colors` と `wording` は動きません。学習データも入れていないので、下の学習用のコードは読むためのものです。

## コードの場所

| 内容 | 場所 |
|---|---|
| 環境（腕・手・箸・豆） | `sim/demo2` `sim/demo4` `work/arm` `shared` |
| 手本を作る制御 | `sim/demo3` |
| SmolVLA の追加学習 | `work/smolvla/run3prep` |
| 近づく動きの学習 | `sim/start` |
| 豆の位置を読む部品と、その学習 | `sim/first/new.py` `sim/reader` |
| つまむ制御（色は知らない） | `sim/nearest` `sim/capture` `sim/grasp2` |
| 通しの試験（色） | `sim/final/run.py` |
| いろいろな頼み方の学習と試験 | `sim/flex` |
| 動画 | `sim/movie`（試験の記録が要る） |

フォルダ名は、実験したときのままです。使った物のライセンスは [THIRD_PARTY.md](../THIRD_PARTY.md) にあります。
