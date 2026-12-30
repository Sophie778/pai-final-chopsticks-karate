"""check_form.py REF ROLL...: how many of the written conditions of the form are met (the ranges were fixed before measuring)."""
import sys, json, numpy as np, mujoco
m = mujoco.MjModel.from_xml_path('data/unitree_g1/scene.xml'); d = mujoco.MjData(m)
SOLE = {b: [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(b).id and m.geom_type[g] == 2] for b in ('left_ankle_roll_link', 'right_ankle_roll_link')}
G, H, S0, S1 = slice(95, 121), slice(225, 296), 124, 213      # holds, seam, punch stop
yaw = lambda M: np.arctan2(M[1, 0], M[0, 0]); wrap = lambda a: np.degrees((a+np.pi) % (2*np.pi)-np.pi); ang = lambda a, b: np.degrees(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b), -1, 1)))
def frames(Q):
    o = []
    for q in Q:
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); X = lambda b: d.body(b).xpos.copy(); M = lambda b: d.body(b).xmat.reshape(3, 3).copy(); r = {}
        T = M('torso_link'); r['head'] = (X('torso_link')+.4*T[:, 2])[2]; r['pelvis'] = X('pelvis')[2]; r['tilt'] = np.degrees(np.arccos(min(1, T[2, 2])))
        F = {}
        for s in ('left', 'right'):
            A = M(s+'_ankle_roll_link'); F[s] = dict(p=np.mean([d.geom_xpos[g] for g in SOLE[s+'_ankle_roll_link']], 0), y=yaw(A), low=min(d.geom_xpos[g][2]-m.geom_size[g][0] for g in SOLE[s+'_ankle_roll_link']), knee=X(s+'_knee_link'), ankle=X(s+'_ankle_roll_link'), hip=X(s+'_hip_yaw_link'))
        for front, rear in (('left', 'right'), ('right', 'left')):
            f, b = F[front], F[rear]; u = np.array([np.cos(f['y']), np.sin(f['y'])]); l = np.array([-u[1], u[0]]); v = (f['p']-b['p'])[:2]; k = front[0]
            shin = f['knee']-f['ankle']
            r.update({k+'len': v@u, k+'wid': abs(v@l), k+'w': (d.subtree_com[1][:2]-b['p'][:2])@v/(v@v), k+'rear': abs(wrap(b['y']-f['y'])), k+'shin': ang(shin, np.array([0, 0, 1.])), k+'rknee': ang(b['hip']-b['knee'], b['knee']-b['ankle']), k+'hipyaw': abs(wrap(yaw(M('pelvis'))-f['y']))})
        fist = {s: X(s+'_wrist_yaw_link')+.1*M(s+'_wrist_yaw_link')[:, 0] for s in F}; P = M('pelvis')
        r['fist_knee'] = fist['left'][2]-F['left']['knee'][2]; r['shoulder'] = np.linalg.norm(X('left_shoulder_roll_link')-X('right_shoulder_roll_link'))
        rel = T.T@(fist['right']-X('torso_link')); r['fist_side'] = abs(rel[1]); r['fist_drop'] = X('right_shoulder_pitch_link')[2]-fist['right'][2]
        r['elbow'] = ang(X('right_elbow_link')-X('right_shoulder_yaw_link'), X('right_wrist_yaw_link')-X('right_elbow_link'))
        r['Rf'], r['Lf'] = rel, T.T@(fist['left']-X('torso_link')); r['rlow'] = F['right']['low']; r['gap'] = (F['right']['p']-F['left']['p'])[:2]; r['ly'] = F['left']['y']; o.append(r)
    return o
def judge(Q):
    f = frames(Q); A = lambda k, s: np.array([x[k] for x in f[s]]); mean = lambda k, s: float(A(k, s).mean()); step = slice(S0, S1+1); R = {}
    def add(n, v, lo, hi): R[n] = (float(v), bool(lo <= v <= hi))
    sh = mean('shoulder', G)
    add('下段 前足の重さ %', 100*mean('lw', G), 50, 70); add('下段 後ろ足の開き 度', mean('lrear', G), 15, 35); add('下段 後ろ膝の曲がり 度', mean('lrknee', G), 0, 15); add('下段 前すねの傾き 度', mean('lshin', G), 0, 10)
    add('下段 上体の傾き 度', mean('tilt', G), 0, 5); add('下段 腰の半身 度', mean('lhipyaw', G), 30, 60); add('下段 足の横幅/肩幅', mean('lwid', G)/sh, .8, 1.2); add('下段 足の前後/肩幅', mean('llen', G)/sh, 1.5, 2.5); add('下段 拳と膝の間 cm', 100*mean('fist_knee', G), 10, 20)
    add('移動 頭の高さの幅 cm', 100*np.ptp(A('head', step)), 0, 3); add('移動 腰の高さの幅 cm', 100*np.ptp(A('pelvis', step)), 0, 3); add('移動 上体の最大の傾き 度', A('tilt', step).max(), 0, 5)
    low = A('rlow', step); add('移動 足の浮き cm', 100*low.max(), 0, 3)
    g, ly = A('gap', step), A('ly', step); al = g[:, 0]*np.cos(ly)+g[:, 1]*np.sin(ly); si = np.abs(-g[:, 0]*np.sin(ly)+g[:, 1]*np.cos(ly)); i = int(np.argmax(al > 0)); add('移動 すれ違う時の足の間 cm', 100*si[i], 0, 15)
    add('突き 前足の重さ %', 100*mean('rw', H), 50, 70); add('突き 後ろ膝の曲がり 度', mean('rrknee', H), 0, 15); add('突き 上体の傾き 度', mean('tilt', H), 0, 5); add('突き 腰の正面からのずれ 度', mean('rhipyaw', H), 0, 10)
    add('突き 拳の中心線からのずれ cm', 100*mean('fist_side', H), 0, 3); add('突き 拳が肩より下 cm', 100*mean('fist_drop', H), 0, 20); add('突き 肘の曲がり 度', mean('elbow', H), 0, 15)
    def arrive(k): p = A(k, slice(0, len(f))); e = np.linalg.norm(p-p[H].mean(0), axis=1); far = np.flatnonzero(e[:H.start] > .05); return far[-1]+1
    lift = np.flatnonzero(low > .008); land = S0+lift[-1]+1 if len(lift) else S0; ap, ah = arrive('Rf'), arrive('Lf')
    add('決まる時 突きと引き手の差 秒', abs(ap-ah)*.02, 0, .1); add('決まる時 着地と突きの差 秒', abs(ap-land)*.02, 0, .1); return R
if __name__ == '__main__':
    ref = judge(np.load(sys.argv[1])['qpos']); T = [judge(np.load(p)['qpos']) for p in sys.argv[2:]]; n = len(T); out = {}
    for k in ref:
        v = np.array([t[k][0] for t in T]); c = sum(t[k][1] for t in T); out[k] = dict(ref=round(ref[k][0], 2), ref_ok=ref[k][1], mean=round(float(v.mean()), 2), lo=round(float(v.min()), 2), hi=round(float(v.max()), 2), ok=c, n=n)
        print(('○' if c >= .9*n else '×'), k, '| 手本', out[k]['ref'], '○' if ref[k][1] else '×', '| ロボット', out[k]['mean'], f"({out[k]['lo']}〜{out[k]['hi']})", f'{c}/{n}')
    print('ロボット', sum(o['ok'] >= .9*n for o in out.values()), '/', len(out), ' 手本', sum(o['ref_ok'] for o in out.values()), '/', len(out)); json.dump(out, open('results/form_check.json', 'w'), ensure_ascii=False, indent=1)
