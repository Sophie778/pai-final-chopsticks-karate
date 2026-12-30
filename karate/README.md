# 指南書の言葉から、ロボットに空手の型を教える

シミュレーション（MuJoCo）の人型ロボット Unitree G1 が、空手の型「平安初段」の最初の2つの技、左下段払いと右中段追い突きをします。空手の指南書の言葉から、手本の動きと、強化学習の報酬の両方を作りました。

## 結果（すべてシミュレーション）

| 100回の試験 | 転倒 | 下段払いのキメ | 追い突きのキメ |
|---|---:|---:|---:|
| 今の版 | **0** | **100** | **100** |

毎回、始めの関節の角度（±0.86度）、体の重さ（±5%）、床の摩擦（±10%）を変えています。キメは「技が終わる時刻から0.1秒以内に手の速さが最高の1割以下に落ち、続く0.5秒間、毎秒0.2 m 以下を保つ」ことです。

## できていないこと
- 平安初段の21の動きのうち、できたのは最初の2つです。実機と傾いた床では試していません。
- 指南書から取った23の条件のうち、範囲に入ったのは12です。踏み込みの5つは、1つも入っていません。
- 押す力には弱く、胴を0.1秒押す試験で最後まで立っていたのは、50 N で60回中48回、100 N で20回、150 N で8回でした。
- 追い突きのキメは、報酬だけでは一度も合格しませんでした。腕の指令の遅れを計算で補正しています（学習ではない部分）。追い突きの間の膝の支えも、手本から計算した力を足しています。

## 動かし方
確認した環境は Linux、Python 3.13、CPU です。GPU は要りません。画面なしで描画できる EGL が要ります。

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash run.sh demo 1        # results/demo.mp4 ができる
```

| 命令 | 内容 | 期待する結果 |
|---|---|---|
| `bash run.sh demo [番号]` | 1回動かして動画にする。動画に使ったのは1番 | 転倒なし、キメは2つとも合格 |
| `bash run.sh eval100` | 上の表の試験（足裏と床の衝突だけを計算） | 転倒0、キメ100と100 |
| `bash run.sh test 100` | 体の部品どうしの衝突も全部入れた試験 | 転倒0、キメ100と100 |
| `bash run.sh form 20` | 指南書の23の条件に入るか（全部の衝突、20回） | ロボット 12/23、手本 18/23 |
| `bash run.sh push 100 230` | 胴を 100 N で0.1秒押す（230コマ目＝追い突きで止まっている時、20回） | 10/20 |
| `bash run.sh arms oizuki results/new.npz` | 腕の指令の遅れを測って補正する計算（学習ではない） | 補正を足した手本ができる |
| `bash run.sh train [秒]` | 配布した重みから、追い突きの学習を続ける。NVIDIA の GPU が要る | 毎回同じ結果にはならない |

1回目は計算の準備に1分ほどかかります。CPU や版が違うと、数字が少し変わることがあります。

## 報酬（指南書の言葉 → 測るもの → 採点）

| 指南書の言葉 | 測るもの | 採点のしかた |
|---|---|---|
| 「後ろ膝はほぼ伸ばす」「重さは前6、後ろ4」 | 関節の角度、重心の位置（手本との差） | 手本に近いほど高得点 |
| キメ（技の終わりで止まる） | 技の終わりの手と胴の速さ | 0に近いほど高得点 |
| 「頭の高さを変えない」 | 頭の高さ（手本との差） | 差が小さいほど高得点。3 cm で約4割 |
| 「上体を前に倒さない」 | 胴の傾き（手本との差） | 差が小さいほど高得点。8度で約4割 |

何 cm、何度までよいかは指南書に書かれていないので、私たちが決めました。式は `scripts/heian_env.py` の `step` にあります。

## コードの場所

| 内容 | 場所 |
|---|---|
| 環境と報酬 | `scripts/heian_env.py` |
| 学習（PPO、Brax） | `scripts/train_step2.py` `weights/config.json` |
| 2つの重みを切り替えて動かす、試す、押す | `scripts/kata.py` |
| 100回の試験、キメの測り方、23の条件 | `scripts/evaluate_step2.py` `scripts/kime_metric.py` `scripts/check_form.py` |
| 腕の指令の補正 | `scripts/arm_feedforward.py` |
| 手本を作る計算（読むためのもの。途中のファイルは入れていない） | `scripts/solve_zenkutsu_pose.py` `scripts/prepare_clean_gedan.py` `scripts/prepare_oizuki.py` `scripts/join_moves.py` |
| 手本（腕と膝の補正を含む）、追い突きの練習の始めの姿勢 | `reference/move12.npz` `reference/start_bank.npz` |
| 学習した重み（下段払い、追い突き） | `weights/gedan.npz` `weights/oizuki.npz` |

学習の量は、無料枠の GPU（T4）で下段払いに約9時間、追い突きに約12時間です（作り直す前の試行は含みません）。何回かに分けて学習し、途中で手本と報酬を直しているので、1つの命令で最初から同じ重みを作ることはできません。

## 参考にした指南書
[平安初段チェックリスト](https://webudo.net/heian1_checklist)、[Yale 大学空手部の指導書](https://karate.sites.yale.edu/sites/default/files/files/tech_manual_instructor.pdf)、前屈立ちの解説（[1](https://www.themartialway.com.au/zenkutsu-dachi-front-stance/)、[2](https://www.shotokankarateonline.com/blog/shotokan-karate-stances-zenkutsu-dachi-front-stance/)）、[松濤會](https://www.shotokai.jp/en_keiko/en_fundamentals/)

使った物とライセンスは [../THIRD_PARTY.md](../THIRD_PARTY.md) にあります。報酬の作りは [BeyondMimic](https://arxiv.org/abs/2508.08241) を参考にしました。
