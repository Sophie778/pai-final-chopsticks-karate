"""Author Heian Shodan move 2 (right chudan oi-zuki) from the end pose of move 1.

Sources: written karate manuals (see README). Left zenkutsu/gedan-barai -> the right foot glides
through the middle to a right zenkutsu-dachi -> right fist to the solar plexus while
the left fist returns to the hip; hips from half-facing to square; head level kept.
The centre of mass is replanned from whole-body inverse dynamics, as in move 1.
"""
import step2_runtime
import argparse, json
import numpy as np, mujoco
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R
from retarget_step1b import Retarget

p = argparse.ArgumentParser()
p.add_argument('--start', default='work/gedan_50hz.npz'); p.add_argument('--out', default='work/oizuki_50hz.npz')
p.add_argument('--length', type=float, default=.60); p.add_argument('--width', type=float, default=.22); p.add_argument('--rear-yaw', type=float, default=20)
p.add_argument('--stop', type=int, default=80); p.add_argument('--hold', type=int, default=90); p.add_argument('--lift', type=int, nargs=2, default=(34, 68))
p.add_argument('--clearance', type=float, default=.04); p.add_argument('--pass-width', type=float, default=.15); p.add_argument('--swing', type=int, default=24)
p.add_argument('--heel', type=float, default=42); p.add_argument('--com-lead', type=float, default=.75); p.add_argument('--rise', type=int, default=0, help='frames to reach the full clearance; 0 = old slow profile (drags the toes)'); p.add_argument('--gain', type=float, default=.7); p.add_argument('--smooth', type=float, default=1.); p.add_argument('--sink', type=float, default=0.); p.add_argument('--fist', type=float, default=.12); p.add_argument('--turn', type=int, default=16); p.add_argument('--elbow', type=float, default=1.5); p.add_argument('--loops', type=int, default=3); p.add_argument('--margin', type=float, default=.012); p.add_argument('--pose-only', action='store_true')
a = p.parse_args(); S = a.stop; N = S+a.hold; LO, LD = a.lift; dt = .02; k = np.arange(N)
ik = Retarget(); m = ik.m; d = mujoco.MjData(m); q0 = np.load(a.start)['qpos'][-1].copy()
def fk(q): d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
X = lambda n: d.body(n).xpos.copy(); M = lambda n: d.body(n).xmat.reshape(3, 3).copy()
F = ('left_ankle_roll_link', 'right_ankle_roll_link'); sole = lambda b: X(b)+M(b)@ik.sole
Z = lambda t: R.from_euler('z', t, degrees=True).as_matrix(); yaw = lambda T: np.degrees(np.arctan2(T[1, 0], T[0, 0]))
J = {m.joint(i).name: i+5 for i in range(1, m.njnt)}
def s5(k, i, j): u = np.clip((k-i)/(j-i), 0, 1); return 10*u**3-15*u**4+6*u**5
lo, hi = m.jnt_range[1:].T+np.array([[.03], [-.03]])
for s in (0, 6): lo[s+3] = .09                                       # never lock the knees: IK is singular there
for s in (0, 6): lo[s+5] = max(lo[s+5], -.24); hi[s+5] = min(hi[s+5], .24)
def snap(q):
    fk(q); return dict(sole=[sole(b) for b in F], rot=[M(b) for b in F], torso=M('torso_link'), pelvis=M('pelvis'), tz=X('torso_link')[2], com=d.subtree_com[1].copy())
A = snap(q0); H = yaw(A['rot'][0]); u_ = Z(H)[:, 0]; l_ = Z(H)[:, 1]; print('direction', round(H, 1))
def end_pose():
    rear = A['sole'][0].copy(); rear[2] = .001; front = rear+a.length*u_-a.width*l_; front[2] = .001
    FR = [Z(H+a.rear_yaw), Z(H)]; T = Z(H); base = R.from_matrix(T)
    un = lambda x: np.r_[x[:3], (R.from_rotvec(x[3:6])*base).as_quat()[[3, 0, 1, 2]], x[6:]]
    L, U = np.r_[[-3, -3, .4], [-.3]*3, lo], np.r_[[3, 3, 1.], [.3]*3, hi]; pairs = []
    def res(x):
        fk(un(x)); o = []
        for b, t, r in zip(F, (rear, front), FR): o += list(100*(sole(b)-t))+list((30*(M(b)-r)).ravel())
        TM = M('torso_link'); o += list((12*(TM-T)).ravel())+list((12*(M('pelvis')-T)).ravel()); o += list(5*x[[J['waist_roll_joint'], J['waist_pitch_joint']]])
        o += [40*(X('torso_link')[2]-A['tz'])]                                       # keep the head level of move 1
        o += [3*max(x[J['left_knee_joint']]-.14, 0)]; o += list(12*(d.subtree_com[1]-(.4*rear+.6*front))[:2])
        kn, an = X('right_knee_link'), X('right_ankle_roll_link'); o += [8*((kn-an)@u_-.04), 25*((kn-an)@l_)]
        P, tl = X('pelvis'), X('torso_link'); Hr, Hl = M('right_wrist_yaw_link'), M('left_wrist_yaw_link')
        fist = X('right_wrist_yaw_link')+.10*Hr[:, 0]; rel = T.T@(fist-tl)
        o += [20*rel[1], 14*(rel[2]-a.fist), 12*(x[J['right_elbow_joint']]-a.elbow)]                      # centre line, solar plexus height, arm extended
        o += list(2*(T.T@Hr[:, 0]-[1, 0, 0])); o += list(2*(T.T@Hr[:, 1]-[0, 0, -1]))   # forearm level, back of the fist up
        w, el = X('left_wrist_yaw_link'), X('left_elbow_link'); rl = T.T@(w-P); o += list(np.array([10, 6, 10])*(rl-[-.03, .165, .10]))
        fa = T.T@(w-el); fa /= np.linalg.norm(fa); o += list(2.5*(fa-[1, -.05, 0])); o += list(1.5*(T.T@Hl[:, 1]-[0, 0, -1])); o += [4*max((T.T@(el-P))[0]+.2, 0)]
        o += list(8*x[[J[s+'_wrist_'+t+'_joint'] for s in ('left', 'right') for t in ('pitch', 'yaw')]]); o += list(.04*x[6:])
        o += [200*max(.008-mujoco.mj_geomDistance(m, d, int(i), int(j), .03, None), 0) for i, j in pairs]; return o
    x0 = np.r_[(rear+front)[:2]/2, q0[2], 0, 0, 0, q0[7:]]
    for n in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll', 'shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw'):
        i, j = J[f'left_{n}_joint'], J[f'right_{n}_joint']; g = -1 if n.split('_')[-1] in ('roll', 'yaw') else 1; x0[i], x0[j] = g*x0[j], g*x0[i]
    x0[J['right_shoulder_pitch_joint']] = -1.3; x0[J['right_elbow_joint']] = .9; x0[J['right_shoulder_roll_joint']] = 0; x0[J['right_shoulder_yaw_joint']] = 0
    s = least_squares(res, np.clip(x0, L+1e-4, U-1e-4), bounds=(L, U), max_nfev=60)
    for _ in range(2):
        fk(un(s.x)); pairs[:] = [c for c in ik.collision if mujoco.mj_geomDistance(m, d, int(c[0]), int(c[1]), .05, None) < .03]; s = least_squares(res, s.x, bounds=(L, U), max_nfev=25)
    q = un(s.x); fk(q); T_ = M('torso_link'); fist = X('right_wrist_yaw_link')+.10*M('right_wrist_yaw_link')[:, 0]
    print('end pose', json.dumps(dict(cost=round(s.cost, 2), sole_mm=round(1000*max(np.linalg.norm(sole(F[0])-rear), np.linalg.norm(sole(F[1])-front)), 1), knees=np.degrees(q[[J['left_knee_joint']+1, J['right_knee_joint']+1]]).round().tolist(),
        tilt=round(np.degrees(np.arccos(T_[2, 2])), 1), torso_z=[round(A['tz'], 3), round(X('torso_link')[2], 3)], front_weight=round(float((d.subtree_com[1]-rear)@u_/a.length), 2), fist_rel=(T.T@(fist-X('torso_link'))).round(3).tolist(), elbow_deg=round(np.degrees(q[J['right_elbow_joint']+1])), hikite=(T.T@(X('left_wrist_yaw_link')-X('pelvis'))).round(3).tolist(),
        clear_mm=round(1000*min(mujoco.mj_geomDistance(m, d, int(i), int(j), .05, None) for i, j in ik.collision), 1), near_limit=[m.joint(i).name for i in range(1, m.njnt) if min(q[6+i]-lo[i-1], hi[i-1]-q[6+i]) < .02])))
    return q
q1 = end_pose(); B = snap(q1)
if a.pose_only: np.savez(a.out, qpos=np.repeat(q1[None], 100, 0)); raise SystemExit
for P in (A, B): P['sole'] = [np.r_[v[:2], .001] for v in P['sole']]; P['fy'] = [yaw(r) for r in P['rot']]
B['sole'][0] = A['sole'][0]
D2 = np.zeros((N, N))
for i in range(N):
    for j, w in ((i-1, 1), (i, -2), (i+1, 1)): D2[i, np.clip(j, 0, N-1)] += w/dt**2
Hi = np.linalg.inv(np.eye(N)-.64/9.81*D2); J3 = np.diff(D2, axis=0)@Hi
corners = [np.array([m.geom_pos[g]-[0, 0, m.geom_size[g, 0]] for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(b).id and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]) for b in F]
def wrench_zmp(Q):
    e = mujoco.MjData(m); V = np.zeros((N, m.nv)); out = np.zeros((N, 4)); flag = m.opt.disableflags
    for i in range(N): x, y = max(i-1, 0), min(i+1, N-1); mujoco.mj_differentiatePos(m, V[i], (y-x)*dt, Q[x], Q[y])
    Ac = np.gradient(V, dt, axis=0); m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    for i in range(N):
        e.qpos[:] = Q[i]; e.qvel[:] = V[i]; e.qacc[:] = Ac[i]; mujoco.mj_inverse(m, e); f = e.qfrc_inverse[:3]
        t = e.xmat[1].reshape(3, 3)@e.qfrc_inverse[3:6]+np.cross(e.xpos[1], f); out[i] = [-t[1]/f[2], t[0]/f[2], f[2], np.hypot(f[0], f[1])/f[2]]
    m.opt.disableflags = flag; return out
toe = np.array([max(c[0] for c in corners[1])-.01, 0, corners[1][0][2]])-ik.sole; Ry = lambda t: R.from_euler('y', t, degrees=True).as_matrix()
def heel(i): return a.heel*(s5(i, 4, LO) if i <= LO else 1-s5(i, LO, LO+.7*(LD-LO)))   # rear heel rises, the toes push, then the foot levels
def targets(i):
    u = s5(i, LO, LD-4 if a.rise else LD); r = A['sole'][1]*(1-u)+B['sole'][1]*u; along = (r-A['sole'][0])@u_; side = (r-A['sole'][0])@l_
    side = side+(-a.pass_width-side)*np.exp(-(along/.22)**2)*(LO < i < LD)          # through the middle, beside the standing foot
    r = A['sole'][0]+along*u_+side*l_; r[2] = .001+(a.clearance*s5(i, LO-1, LO+a.rise)*(1-s5(i, LD-12, LD)) if a.rise else a.clearance*16*u**2*(1-u)**2)
    y = lambda c, w: A['fy'][c]+(B['fy'][c]-A['fy'][c])*w
    yr = y(1, s5(i, LO, LO+.6*(LD-LO))); r = r+Z(yr)@(toe-Ry(heel(i))@toe)              # pitch about the toes
    return [A['sole'][0], r], [y(0, s5(i, LD-14, S)), yr]
def support(i, yaws, soles):
    P = [(corners[0]-ik.sole)@Z(yaws[0]).T+soles[0]]
    if not LO <= i <= LD:
        c = (corners[1]-ik.sole)@(Z(yaws[1])@Ry(heel(i))).T+soles[1]; P.append(c[c[:, 2] < c[:, 2].min()+.004])
    return ConvexHull(np.concatenate(P)[:, :2]).equations
def plan(off):
    rows, rhs, wt = [], [], np.where(k >= S, 12., 1.); L0 = A['sole'][0][:2]
    for c in range(2):
        want = A['com'][c]+(L0[c]-A['com'][c])*a.com_lead*s5(k, 2, LO+4); want = want+(B['com'][c]-want)*s5(k, LO, S)
        O = np.zeros_like(Hi); pad = lambda G: np.c_[G, O[:len(G)]] if c == 0 else np.c_[O[:len(G)], G]
        rows += [pad(wt[:, None]*Hi), pad(1.5e-3*J3), pad(30*Hi[[0, -1]])]; rhs += [wt*want, np.zeros(N-1), 30*np.r_[A['com'][c], B['com'][c]]]
    G, g = np.concatenate(rows), np.concatenate(rhs); C, h = [], []
    for i in range(N):
        st, sy = targets(i)
        for nx, ny, o in support(i, sy, st): row = np.zeros(2*N); row[i], row[N+i] = nx, ny; C.append(row); h.append(-o-a.margin-nx*off[i, 0]-ny*off[i, 1])
    C, h = np.array(C), np.array(h); act = np.zeros(len(h), bool)
    for _ in range(60):
        z = np.linalg.lstsq(np.r_[G, 30*C[act]], np.r_[g, 30*h[act]], rcond=None)[0]; new = (C@z > h) | (act & (C@z > h-1e-4))
        if (new == act).all(): break
        act = new
    z = z.reshape(2, N).T; return Hi@z, z
arm = np.arange(22, 36); la, ra = arm[:7], arm[7:]; off = np.zeros((N, 2)); best = None
Tq = R.from_matrix(A['torso']); wy = lambda P, n, w: yaw(A[n])+(yaw(B[n])-yaw(A[n]))*w
mid = q0.copy(); mid[arm] = .5*(q0[arm]+q1[arm])
# the right fist travels on a straight line from the hip to the target (torso frame), twisting late
def wrist(arms7): q = q1.copy(); q[ra] = arms7; fk(q); return M('torso_link').T@(X('right_wrist_yaw_link')+.10*M('right_wrist_yaw_link')[:, 0]-X('torso_link'))
armg = [c for c in ik.collision if any(m.body(m.geom_bodyid[int(g)]).name.startswith(('right_shoulder', 'right_elbow', 'right_wrist')) for g in c) and any(m.body(m.geom_bodyid[int(g)]).name in ('torso_link', 'pelvis', 'waist_yaw_link', 'waist_roll_link') for g in c)]
def gap(): return [150*max(.008-mujoco.mj_geomDistance(m, d, int(i), int(j), .03, None), 0) for i, j in armg]
w0, w1 = wrist(q0[ra]), wrist(q1[ra]); GG = np.linspace(0, 1, 13); PA = [q0[ra].copy()]
for g in GG[1:-1]:
    tw = np.r_[np.full(4, g), g, g, g]; ref = q0[ra]*(1-tw)+q1[ra]*tw; want = w0*(1-g)+w1*g
    PA.append(least_squares(lambda x: np.r_[40*(wrist(x)-want), gap(), .6*(x-ref), .6*(x-PA[-1])], np.clip(PA[-1], lo[ra-7]+1e-4, hi[ra-7]-1e-4), bounds=(lo[ra-7], hi[ra-7]), max_nfev=30).x)
PA = np.array(PA+[q1[ra].copy()]); punch = lambda g: np.array([np.interp(g, GG, PA[:, j]) for j in range(7)])
for it in range(a.loops):
    com, zmp = plan(off); Q = np.zeros((N, 36)); prev = q0.copy()
    for i in range(S+1):
        st, sy = targets(i); turn = s5(i, S-a.turn, S-1); tT, pT = Z(wy(A, 'torso', turn)), Z(wy(A, 'pelvis', turn)); base = R.from_matrix(pT)
        g = s5(i, S-a.swing, S); arms = q0[arm]*(1-g)+q1[arm]*g; arms[7:] = punch(g); tz = A['tz']+(B['tz']-A['tz'])*s5(i, LO, S)
        def un(x): q = prev.copy(); q[:3] = x[:3]; q[3:7] = (R.from_rotvec(x[3:6])*base).as_quat()[[3, 0, 1, 2]]; q[7:22] = x[6:]; q[arm] = arms; return q
        def res(x):
            fk(un(x)); o = []
            for c, b in enumerate(F): o += list(100*(sole(b)-st[c]))+list((25*(M(b)-Z(sy[c])@(Ry(heel(i)) if c else np.eye(3)))).ravel())
            o += list(60*(d.subtree_com[1][:2]-com[i])); o += list((12*(M('torso_link')-tT)).ravel()); o += [40*(X('torso_link')[2]-tz)]
            o += list(3*x[3:6])+list(.03*(x[6:]-prev[7:22]))+list(.02*(x[6:]-(q0*(1-turn)+q1*turn)[7:22])); return o
        bl, bh = np.r_[[-3, -3, .3], [-.5]*3, lo[:15]], np.r_[[3, 3, 1.], [.5]*3, hi[:15]]; rv = (R.from_quat(prev[[4, 5, 6, 3]])*base.inv()).as_rotvec()
        s = least_squares(res, np.clip(np.r_[prev[:3], rv, prev[7:22]], bl+1e-5, bh-1e-5), bounds=(bl, bh), max_nfev=10); prev = un(s.x); Q[i] = prev
    Q[S:] = q1
    for i in list(range(S-6, S))+list(range(0, 4)):
        w, t = (s5(i, S-6, S), q1) if i > 10 else (1-s5(i, 0, 4), q0); o = (1-w)*Q[i]+w*t; o[3:7] = Q[i, 3:7]*(1-w)+t[3:7]*w*np.sign(Q[i, 3:7]@t[3:7]); o[3:7] /= np.linalg.norm(o[3:7]); Q[i] = o
    Q[:, 7:] = gaussian_filter1d(Q[:, 7:], 1., axis=0, mode='nearest'); act_ = wrench_zmp(Q); W = gaussian_filter1d(act_[:, :2], 3., axis=0)
    ex = np.array([(support(i, targets(i)[1], targets(i)[0])@np.r_[W[i], 1]).max() for i in range(N)])
    print(f'loop {it}: outside (smoothed) max {100*ex.max():.1f} cm at {ex.argmax()}, >1cm {(ex > .01).sum()}, friction {act_[:, 3].max():.2f}', flush=True)
    if best is None or ex.clip(0).sum() < best[0]: best = (ex.clip(0).sum(), Q.copy(), com.copy())
    off += a.gain*gaussian_filter1d(act_[:, :2]-zmp-off, a.smooth, axis=0); off = off.clip(-.12, .12) if a.rise else off
_, Q, com = best; contact = np.ones((N, 2), np.uint8); contact[LO+1:LD, 1] = 0
np.savez_compressed(a.out, qpos=Q, t=k*dt, contact=contact, source_frames=k.astype(float))
rec, clear = [], []
for i in range(N):
    fk(Q[i]); T = M('torso_link'); rec.append([*sole(F[0]), *sole(F[1]), (X('torso_link')+.4*T[:, 2])[2], np.degrees(np.arccos(min(1, T[2, 2]))), *d.subtree_com[1][:2], *X('right_wrist_yaw_link')])
    if i <= S and i % 2 == 0: c = min((mujoco.mj_geomDistance(m, d, int(x), int(y), .05, None), m.body(m.geom_bodyid[x]).name, m.body(m.geom_bodyid[y]).name) for x, y in ik.collision); clear.append((round(1000*c[0], 1), i, c[1], c[2]))
r = np.array(rec); v = np.linalg.norm(np.diff(r[:, 10:13], axis=0), axis=1)/dt; jv = np.abs(np.diff(Q[:, 7:], axis=0))/dt
fk(q1); sh, el, wr = X('right_shoulder_yaw_link'), X('right_elbow_link'), X('right_wrist_yaw_link'); c_ = (el-sh)@(wr-el)/np.linalg.norm(el-sh)/np.linalg.norm(wr-el); print('elbow bend deg', round(np.degrees(np.arccos(c_)), 1), 'peak frame', int(v.argmax()), 'arm joint max', round(jv[:, 22:29].max(), 1))
print(json.dumps(dict(left_slide_mm=round(1000*np.ptp(r[:, :2], axis=0).max(), 1), head_cm=[round(100*float(r[t, 6]), 1) for t in range(0, S+1, 10)], tilt_max=round(r[:, 7].max(), 1), com_err_mm=round(1000*np.linalg.norm(r[:, 8:10]-com, axis=1).max(), 1),
    hand_peak=round(v.max(), 2), joint_vel=[round(jv.max(), 1), m.joint(1+int(jv.max(0).argmax())).name], min_clear=sorted(clear)[:3])))
