# 使った物とライセンス

## 箸（chopsticks/）

| 使った物 | 版 | ライセンス | 入手先 | 同梱 |
|---|---|---|---|---|
| MuJoCo Menagerie：Franka Emika Panda の形状データ | 59ファイル | Apache-2.0 | https://github.com/google-deepmind/mujoco_menagerie | あり（形状は変更なし、LICENSE も同梱） |
| MuJoCo Menagerie：Shadow Hand の形状データ | 13ファイル | Apache-2.0（© 2022 Shadow Robot Company Ltd） | 同上 | あり（同上） |
| SmolVLA（lerobot/smolvla_base） | 5e8d12a6 | Apache-2.0 | https://huggingface.co/lerobot/smolvla_base | なし |
| SmolVLM2-500M-Video-Instruct（設定と単語表） | 4cde9d20 | Apache-2.0 | https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct | なし |
| LeRobot | 0.7.1 | Apache-2.0 | PyPI | なし |
| MuJoCo | 4.1.0 | Apache-2.0 | PyPI | なし |
| PyTorch / torchvision | 2.15.0 / 0.29.2 | BSD-3-Clause ほか / BSD | https://pytorch.org | なし |
| Transformers / Accelerate / safetensors | 5.22.2 / 1.16.0 / 0.8.0 | Apache-2.0 | PyPI | なし |
| Gymnasium | 1.4.0 | MIT | PyPI | なし |
| NumPy / PyArrow | 2.5.5 / 26.0.1 | BSD-3-Clause ほか / Apache-2.0 | PyPI | なし |
| PyAV / OpenCV / Pillow | 15.1.0 / 4.14.0.94 / 13.0.0 | BSD-3-Clause / Apache-2.0 / MIT-CMU | PyPI | なし |
| num2words（SmolVLM2 の読み込みに必要） | 0.5.14 | LGPL | PyPI | なし |

`chopsticks/work/arm/model_10.xml` は、Panda に Shadow Hand の右手をつなぎ、手首・接触・駆動の設定を変え、箸・台・豆・床・カメラを足したものです。ほかの依存ライブラリは `chopsticks/requirements.txt` にあります。

## 型（karate/）

| 使った物 | 版 | ライセンス | 入手先 | 同梱 |
|---|---|---|---|---|
| MuJoCo Menagerie：Unitree G1 の模型 | c78175e2 | BSD-3-Clause（© 2016-2023 HangZhou YuShu Technology / Unitree Robotics） | https://github.com/google-deepmind/mujoco_menagerie | あり（変更なし、LICENSE も同梱） |
| CMU Motion Capture Database 135番・試行6（最初の構えの姿勢に使用） | 2026-12-20 取得 | 複製・改変・再配布は自由、データそのものの再販は不可 | https://mocap.cs.cmu.edu/ | 元データはなし。1コマ目の姿勢をロボットに合わせた形だけ、`karate/reference/` の手本に含む |
| MuJoCo / MuJoCo MJX | 4.2.0 | Apache-2.0 | PyPI | なし |
| Brax | 0.14.2 | Apache-2.0 | PyPI | なし |
| JAX / Flax / Optax | 0.12.1 / 0.12.12 / 0.2.9 | Apache-2.0 | PyPI | なし |
| NumPy / SciPy | 2.5.5 / 1.18.1 | BSD-3-Clause ほか / BSD | PyPI | なし |
| imageio / imageio-ffmpeg / Pillow | 2.38.2 / 0.8.2 / 13.0.0 | BSD-2-Clause / BSD-2-Clause / MIT-CMU | PyPI | なし |

型の学習した重み（`karate/weights/`）は、上の模型と手本の中で、この課題のために学習したものです。ほかの人の重みは使っていません。ライセンスは MIT です。

CMU のデータについて：元の姿勢から作った部分も、データそのものとして再販することはできません。本作品の一部に Carnegie Mellon University の Motion Capture Database（mocap.cs.cmu.edu）を使いました。このデータベースは NSF EIA-0196217 の支援を受けています。
