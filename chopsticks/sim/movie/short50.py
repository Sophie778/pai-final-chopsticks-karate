"""80 s chopstick part, 1080p 50 fps, captions bottom centre. Each scene is its own file, so the order can change.
usage: cpu.sh short50.py SCENE ... [still]   then: .venv/bin/python sim/movie/join50.py"""
import sys
from pathlib import Path
from common import prepare_cv, env_for
prepare_cv()
import numpy as np, mujoco as mj, av
from PIL import Image, ImageDraw, ImageFont
from core import *

P = __import__('os').environ['FONT']  # any Japanese bold font
F = lambda n: ImageFont.truetype(P, n)
W, H, BLUE, ORANGE, GREY, RED = 1920, 1080, '#0b5cad', '#b34700', '#8a8a8a', '#b00020'
CH = 'work/final/final/trial-{:02}-chosen.npz'; FX = 'work/flex/run/final/trial-{:02}-model.npz'; NO = 'work/ask/dev/trial-{:02}-none.npz'


def put(d, xy, t, n, fill='black', anchor='mm', wide=W-60):
    while d.textlength(t, font=F(n)) > wide: n -= 1
    d.text(xy, t, font=F(n), fill=fill, anchor=anchor)


def caption(im, main, note):
    d = ImageDraw.Draw(im, 'RGBA'); d.rectangle((0, 920, W, H), fill=(255, 255, 255, 235))
    put(d, (W/2, 972), main, 50); put(d, (W/2, 1042), note, 27, '#444')
    return im


class View:
    def __init__(self, path, w, h, near=False):
        self.row, z = read_trial(Path(path)); self.q, self.actors = z['qpos'], [str(a) for a in z['actors']]
        t = z['tips']; self.path = np.stack([np.convolve(np.pad(t[:, j], 25, mode='edge'), np.ones(51)/51, 'valid') for j in range(3)], 1)
        self.e = env_for(self.row['seed']); self.e.reset(seed=self.row['seed'], options={'instruction': instruction('red')})
        g = self.e.model.vis.global_; g.offwidth, g.offheight = max(w, 640), max(h, 640)
        self.r = mj.Renderer(self.e.model, height=h, width=w); self.near, self.size = near, (w, h)
        c = self.cam = mj.MjvCamera(); c.type = mj.mjtCamera.mjCAMERA_FREE; c.azimuth = 125
        c.lookat[:] = [.01, 0., .555]; c.distance, c.elevation = (.15, -28) if near else (.38, -24)

    def shot(self, k):
        k = min(k, len(self.q)-1); self.e.data.qpos[:] = self.q[k]; mj.mj_forward(self.e.model, self.e.data)
        if self.near:
            self.cam.lookat[:] = self.path[k]+[0, 0, .02]; self.cam.lookat[2] = min(max(self.cam.lookat[2], .51), .60)
        self.r.update_scene(self.e.data, camera=self.cam); return Image.fromarray(self.r.render())

    def who(self, k):
        a = self.actors[min(k, len(self.actors)-1)]
        return ('SmolVLA が動かす', BLUE) if a.startswith('SmolVLA') else ('つまむ制御が動かす', ORANGE) if a == 'controller' else ('切り替え', GREY)


def row_of(items, main, note, sec, heads):
    w = W//len(items); vs = [View(p, w, 740) for p in items]
    for k in range(sec*50):
        im = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(im)
        for i, v in enumerate(vs):
            im.paste(v.shot(k), (i*w, 110)); big, small = heads[i]
            put(d, (i*w+w/2, 38 if small else 55), big, 42, wide=w-20)
            if small: put(d, (i*w+w/2, 86), small, 28, '#444', wide=w-20)
            t, c = v.who(k); put(d, (i*w+w/2, 884), t, 32, c)
        yield caption(im, main, note)


SIM = 'シミュレーション・等倍速'
def opening():
    v = View(CH.format(8), W, H, near=True)
    for k in range(60, 360): yield caption(v.shot(k), '5本指のロボットの手が、箸で豆をつまむ', '片方を手に固定した練習用の箸 ／ '+SIM)


def words(): yield from row_of([CH.format(i) for i in (6, 7, 8)], '言葉を変えると、つまむ豆が変わる', '3色とも成功した最初の並び ／ 頼み方は英語 ／ '+SIM, 12, [(f'「{c}の豆を取って皿へ」', '') for c in '赤緑白'])


def same(): yield from row_of([NO.format(i) for i in SAME], '豆の位置を渡さないと、何色と頼んでもほぼ同じ所へ向かった', 'つまむ所は、一番近い豆をつまむ制御 ／ '+SIM, 6, [(f'「{c}の豆を取って皿へ」', '') for c in '赤緑白'])


def flex(): yield from row_of([FX.format(i) for i in (6, 7)], '学習に出てこない頼み方でも運べた', '成功した例。成功は 色の言い換え 20回中11回、位置関係 20回中11回 ／ 頼み方は英語 ／ '+SIM, 12,
                              [('「バレンタイン色の豆を」', 'let us have the valentine-colored bean'), ('「一番左の白い豆を」', 'my choice is the white bean sitting leftmost')])


def failures(): yield from row_of([CH.format(i) for i in (15, 1, 19)], '60回中15回は失敗した', '失敗の種類ごとに最初の1回 ／ '+SIM, 12, [('違う色の豆をつまんだ：9回', '頼んだのは「赤の豆」'), ('途中で落とした：5回', '頼んだのは「緑の豆」'), ('つまめなかった：1回', '頼んだのは「緑の豆」')])


def page(main, note):
    im = Image.new('RGB', (W, H), 'white'); return im, ImageDraw.Draw(im), lambda sec: (yield from [caption(im, main, note)]*(sec*50))


def system():
    im, d, hold = page('モデルの中から豆の位置を読んで、動きに渡す', '下ろしてつまむ約2秒は、色を知らない設計した制御。動いている時間の79%は SmolVLA が動かす')
    def box(x, y, w, h, t, c):
        d.rounded_rectangle((x, y, x+w, y+h), 18, fill=c); d.multiline_text((x+w/2, y+h/2), t, font=F(38), fill='white', anchor='mm', align='center', spacing=14)
    def arrow(x, x2, y): d.line((x, y, x2-10, y), fill='black', width=7); d.polygon([(x2, y), (x2-24, y-15), (x2-24, y+15)], fill='black')
    y = 170; box(50, y, 380, 230, 'カメラ画像\n＋\n「赤の豆を…」', '#444444'); box(520, y, 400, 230, 'SmolVLA\n画像と言葉を\n読む', BLUE); box(1010, y, 390, 230, '読み取り部品\n（別に学習）', '#2e7d32'); box(1490, y, 380, 230, 'SmolVLA\n動きを作る', BLUE)
    for a, b in ((430, 515), (920, 1005), (1400, 1485)): arrow(a, b, y+115)
    put(d, (1443, y+265), '豆の位置', 34)
    y = 600; put(d, (50, y-55), '1回の流れ', 38, anchor='lm'); box(50, y, 540, 180, '近づく\nSmolVLA', BLUE); box(690, y, 540, 180, '下ろしてつまむ\n設計した制御', ORANGE); box(1330, y, 540, 180, '運んで放す\nSmolVLA', BLUE)
    arrow(590, 685, y+90); arrow(1230, 1325, y+90); yield from hold(12)


def result():
    im, d, hold = page('頼んだ色の豆を、60回中45回 皿に運べた', '初めて使う20通りの並び×3色。同じ場面で比較。合格の線（真ん中へ動かすだけより+12回）を先に決め、1回だけ測った')
    for i, (n, v, c) in enumerate((('今の版', 45, BLUE), ('前の版', 23, GREY), ('豆の真ん中へ動かすだけ', 15, GREY), ('わざと違う色を伝える', 4, GREY))):
        y = 120+i*190; put(d, (690, y+55), n, 44, anchor='rm'); d.rectangle((730, y, 730+v*20, y+110), fill=c); put(d, (755+v*20, y+55), f'{v}回', 52, anchor='lm')
    yield from hold(10)


def limits():
    im, d, hold = page('できていないこと', 'すべてシミュレーションの結果')
    for i, t in enumerate(('・豆の位置を読む部品なしでは、言葉で豆を選べていない', '・下ろしてつまむ所は、学習した動きではない', '・実機や、違う机・違う形の豆では試していない')): put(d, (200, 230+i*200), t, 54, anchor='lm')
    yield from hold(10)


SAME = (0, 1, 2)
if __name__ == '__main__':
    D = Path('work/movie/s50'); D.mkdir(exist_ok=True)
    for name in [a for a in sys.argv[1:] if a != 'still']:
        if 'still' in sys.argv:
            for n, im in enumerate(globals()[name]()):
                if n == 250: im.resize((960, 540)).save(D/f'{name}.png'); break
            continue
        with av.open(str(D/f'{name}.tmp.mp4'), 'w') as o:
            s = o.add_stream('libx264', rate=50); s.width, s.height, s.pix_fmt, s.thread_count = W, H, 'yuv420p', 1
            s.options = {'crf': '18', 'preset': 'veryfast', 'threads': '1', 'x264-params': 'lookahead-threads=1:sync-lookahead=0'}; n = 0
            for im in globals()[name]():
                n += 1
                for p in s.encode(av.VideoFrame.from_image(im)): o.mux(p)
            for p in s.encode(): o.mux(p)
        (D/f'{name}.tmp.mp4').rename(D/f'{name}.mp4'); print(name, n/50, 's', flush=True)
