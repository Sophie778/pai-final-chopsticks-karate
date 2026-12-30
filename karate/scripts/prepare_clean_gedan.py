"""Author a clean Heian Shodan move 1 (turn left, zenkutsu-dachi, gedan-barai).

Not motion capture: the shape follows written karate manuals (see README). Start pose is
the first frame of the retargeted CMU motion. Feet, centre of mass, torso and
arms are planned separately, then solved per frame by IK. The centre of mass
is replanned from whole-body inverse dynamics until the ground reaction stays
inside the feet (a point-mass plan alone was infeasible by up to 46 cm).
"""
import step2_runtime
import argparse, json
from pathlib import Path
import numpy as np, mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from retarget_step1b import Retarget

p = argparse.ArgumentParser()
p.add_argument('--end-pose', default='work/end_fist.npz')
p.add_argument('--out', default='work/clean_gedan_50hz.npz')
p.add_argument('--stop', type=int, default=66); p.add_argument('--n', type=int, default=156)
p.add_argument('--lift', type=int, nargs=2, default=(22, 52)); p.add_argument('--clearance', type=float, default=.05)
p.add_argument('--sink-end', type=int, default=None); p.add_argument('--loops', type=int, default=5); p.add_argument('--margin', type=float, default=.012); p.add_argument('--swing', type=int, default=24); a = p.parse_args(); N, S = a.n, a.stop; LO, LD = a.lift
ik = Retarget(); m = ik.m; d = mujoco.MjData(m)
q0 = np.load('reference/start_pose.npz')['qpos'][0].copy(); q1 = np.load(a.end_pose)['qpos'][0].copy()
def fk(q): d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
X = lambda n: d.body(n).xpos.copy(); M = lambda n: d.body(n).xmat.reshape(3, 3).copy()
F = ('left_ankle_roll_link', 'right_ankle_roll_link'); sole = lambda b: X(b)+M(b)@ik.sole
J = {m.joint(i).name: i+5 for i in range(1, m.njnt)}   # index into x = [root 6, joints]
def yoi():
    # Hachiji-dachi: heels about hip/shoulder width, toes slightly out, knees almost straight,
    # both fists in front of the thighs, elbows a little bent, trunk upright.
    fk(q0); c = (sole(F[0])+sole(F[1]))/2; st = [c+[0, .13, 0], c-[0, .13, 0]]
    for v in st: v[2] = .001
    I = np.eye(3); ry = [R.from_euler('z', t, degrees=True).as_matrix() for t in (18, -18)]
    l, h = m.jnt_range[1:].T+np.array([[.03], [-.03]]); l, h = np.r_[[-3, -3, .4], [-.3]*3, l], np.r_[[3, 3, 1.], [.3]*3, h]
    un = lambda x: np.r_[x[:3], R.from_rotvec(x[3:6]).as_quat()[[3, 0, 1, 2]], x[6:]]
    def res(x):
        fk(un(x)); o = []
        for b, t, rr in zip(F, st, ry): o += list(100*(sole(b)-t))+list((25*(M(b)-rr)).ravel())
        o += list((12*(M('torso_link')-I)).ravel())+list((8*(M('pelvis')-I)).ravel())+list(30*(d.subtree_com[1]-c)[:2])
        o += [4*(x[J[k+'_knee_joint']]-.15) for k in ('left', 'right')]
        for k, g in (('left', 1), ('right', -1)):
            H = M(k+'_wrist_yaw_link'); fist = X(k+'_wrist_yaw_link')+.08*H[:, 0]
            o += list(8*(fist-X('pelvis')-[.20, g*.10, -.10])); o += list(1.*(H[:, 1]*g-[.75, g*.6, 0]))   # backs of the fists forward
            o += [3*x[J[k+'_wrist_pitch_joint']], 3*x[J[k+'_wrist_yaw_joint']]]
        o += list(.05*x[6:]); return o
    x0 = np.r_[q0[:3], 0, 0, 0, q0[7:]]; s = least_squares(res, np.clip(x0, l+1e-4, h-1e-4), bounds=(l, h), max_nfev=60)
    return un(s.x)
q0 = yoi(); fk(q0); print('yoi knee', q0[[J['left_knee_joint']+1, J['right_knee_joint']+1]].round(2), 'fists', [(X(k+'_wrist_yaw_link')+.08*M(k+'_wrist_yaw_link')[:, 0]-X('pelvis')).round(2).tolist() for k in ('left', 'right')], 'clear mm', round(1000*min(mujoco.mj_geomDistance(m, d, int(x), int(y), .05, None) for x, y in ik.collision), 1))
def s5(k, i, j): u = np.clip((k-i)/(j-i), 0, 1); return 10*u**3-15*u**4+6*u**5
def snap(q):
    fk(q); return dict(sole=[sole(b) for b in F], rot=[M(b) for b in F], torso=M('torso_link'), pelvis=M('pelvis'), tz=X('torso_link')[2], com=d.subtree_com[1].copy())
A, B = snap(q0), snap(q1)
q1[:2] += (A['sole'][1]-B['sole'][1])[:2]; B = snap(q1)   # same planted right foot in both key poses
yaw = lambda T: np.degrees(np.arctan2(T[1, 0], T[0, 0])); Z = lambda t: R.from_euler('z', t, degrees=True).as_matrix()
for P in (A, B): P['sole'] = [np.r_[v[:2], .001] for v in P['sole']]; P['fy'] = [yaw(r) for r in P['rot']]
A['sole'][1] = B['sole'][1] = (A['sole'][1]+B['sole'][1])/2      # planted foot only pivots
# --- centre of mass: LIPM tracking of a support plan -------------------------------
zc = .64; dt = .02; k = np.arange(N); sR = A['sole'][1][:2]
D2 = np.zeros((N, N))
for i in range(N):
    for j, w in ((i-1, 1), (i, -2), (i+1, 1)): D2[i, np.clip(j, 0, N-1)] += w/dt**2
H = np.eye(N)-zc/9.81*D2; Hi = np.linalg.inv(H); J3 = np.diff(D2, axis=0)@Hi
from scipy.spatial import ConvexHull
from scipy.ndimage import gaussian_filter1d
fb = [m.body(b).id for b in F]
corners = [np.array([m.geom_pos[g]-[0, 0, m.geom_size[g, 0]] for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]) for b in fb]
assert all(len(c) >= 4 for c in corners)
def wrench_zmp(Q):
    """Zero-moment point of the whole body (contacts off), plus vertical and friction demand."""
    e = mujoco.MjData(m); V = np.zeros((N, m.nv)); out = np.zeros((N, 4)); flag = m.opt.disableflags
    for i in range(N):
        x, y = max(i-1, 0), min(i+1, N-1); mujoco.mj_differentiatePos(m, V[i], (y-x)*dt, Q[x], Q[y])
    Ac = np.gradient(V, dt, axis=0); m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    for i in range(N):
        e.qpos[:] = Q[i]; e.qvel[:] = V[i]; e.qacc[:] = Ac[i]; mujoco.mj_inverse(m, e)
        f = e.qfrc_inverse[:3]; t = e.xmat[1].reshape(3, 3)@e.qfrc_inverse[3:6]+np.cross(e.xpos[1], f)
        out[i] = [-t[1]/f[2], t[0]/f[2], f[2], np.hypot(f[0], f[1])/f[2]]
    m.opt.disableflags = flag; return out
def support(i, yaws, soles):
    on = [0, 1] if not LO <= i <= LD else [1]
    P = np.concatenate([(corners[c]-ik.sole)@Z(yaws[c]).T+soles[c] for c in on])[:, :2]
    return ConvexHull(P).equations
def targets(i):
    u = s5(i, LO, LD); L = A['sole'][0]*(1-u)+B['sole'][0]*u; L[2] += a.clearance*(16*u**2*(1-u)**2)
    return [L, A['sole'][1]], [A['fy'][0]+(B['fy'][0]-A['fy'][0])*u, A['fy'][1]+(B['fy'][1]-A['fy'][1])*s5(i, LO-6, LD-3)]
def plan(off):
    """Least-squares ZMP plan; half-planes of the real feet are enforced on ZMP + whole-body offset."""
    rows, rhs, wt = [], [], np.where(k >= S, 12., 1.)
    for c in range(2):
        want = A['com'][c]+(sR[c]-A['com'][c])*.75*s5(k, 4, LO+2); want = want+(B['com'][c]-want)*s5(k, LO-6, S)
        O = np.zeros_like(Hi); pad = lambda G: np.c_[G, O[:len(G)]] if c == 0 else np.c_[O[:len(G)], G]
        rows += [pad(wt[:, None]*Hi), pad(1.5e-3*J3), pad(30*Hi[[0, -1]])]; rhs += [wt*want, np.zeros(N-1), 30*np.r_[A['com'][c], B['com'][c]]]
    G, g = np.concatenate(rows), np.concatenate(rhs); C, h = [], []
    for i in range(N):
        st, sy = targets(i)
        for nx, ny, o in support(i, sy, st):
            row = np.zeros(2*N); row[i], row[N+i] = nx, ny; C.append(row); h.append(-o-a.margin-nx*off[i, 0]-ny*off[i, 1])
    C, h = np.array(C), np.array(h); act = np.zeros(len(h), bool)
    for _ in range(60):
        z = np.linalg.lstsq(np.r_[G, 30*C[act]], np.r_[g, 30*h[act]], rcond=None)[0]; new = C@z > h-1e-5*(act)
        new |= act & (C@z > h-1e-4)
        if (new == act).all(): break
        act = new
    z = z.reshape(2, N).T; return Hi@z, z
# --- arms: key poses in joint space --------------------------------------------------
arm = np.arange(22, 36); la, ra = np.arange(22, 29), np.arange(29, 36)
lo, hi = m.jnt_range[1:].T+np.array([[.03], [-.03]]); lo, hi = np.r_[np.full(7, -9), lo], np.r_[np.full(7, 9), hi]
def windup():
    q = q0.copy()
    def res(x):
        q[arm] = x; fk(q); T = M('torso_link'); t = X('torso_link'); rel = lambda n: T.T@(X(n)-t)
        w = rel('left_wrist_yaw_link'); r = rel('right_wrist_yaw_link'); hL = M('left_wrist_yaw_link'); o = []
        fist = w+T.T@hL[:, 0]*.08
        o += list(10*(fist-np.array([.05, -.17, .34]))); o += list(5*(r-np.array([.30, -.04, .06])))   # fist by the far ear; right arm reaches down-front
        o += [.5*(T.T@hL[:, 1])[0]]; o += list(.05*(x-q0[arm])); o += list(.4*x[[5, 6, 12, 13]])
        o += [40*max(.015-mujoco.mj_geomDistance(m, d, int(i), int(j), .05, None), 0) for i, j in apairs]
        return o
    names = lambda g: m.body(m.geom_bodyid[g]).name
    apairs = [c for c in ik.collision if any(s in names(c[0])+names(c[1]) for s in ('elbow', 'wrist', 'shoulder'))]
    x0 = q0[arm].copy(); x0[:4] = [-1.2, 0., -.9, -.6]; x0[7:11] = [-.8, 0., .3, .9]
    apairs_all, apairs = apairs, []
    s = least_squares(res, np.clip(x0, lo[arm]+1e-3, hi[arm]-1e-3), bounds=(lo[arm], hi[arm]), max_nfev=60)
    for _ in range(2):
        q[arm] = s.x; fk(q); apairs = [c for c in apairs_all if mujoco.mj_geomDistance(m, d, int(c[0]), int(c[1]), .05, None) < .03]
        s = least_squares(res, s.x, bounds=(lo[arm], hi[arm]), max_nfev=25)
    q[arm] = s.x; fk(q); T = M('torso_link'); print('windup fist rel torso', (T.T@(X('left_wrist_yaw_link')+M('left_wrist_yaw_link')[:, 0]*.08-X('torso_link'))).round(3))
    return s.x
W1 = windup(); Q = np.zeros((N, 36)); contact = np.ones((N, 2), np.uint8); prev = q0.copy(); body = np.r_[np.arange(3), np.arange(7, 22)]
r0 = R.from_matrix(A['pelvis'])
off = np.zeros((N, 2)); best = None
for it in range(a.loops):
    com, zmp = plan(off)
    for i in range(S+1):
        turn = s5(i, 10, S-1); st, sy = targets(i)
        contact[i, 0] = not (LO < i < LD)
        tT = Z(yaw(A['torso'])+(yaw(B['torso'])-yaw(A['torso']))*turn); pT = Z(yaw(A['pelvis'])+(yaw(B['pelvis'])-yaw(A['pelvis']))*turn)
        tz = A['tz']+(B['tz']-A['tz'])*s5(i, 6, a.sink_end or S)
        arms = q0[arm]*(1-s5(i, 6, LD-14))+W1*s5(i, 6, LD-14); g = s5(i, S-a.swing, S); arms = arms*(1-g)+q1[arm]*g; arms[8] -= .30*np.sin(np.pi*g)
        base = R.from_matrix(pT)
        def un(x):
            q = prev.copy(); q[:3] = x[:3]; q[3:7] = (R.from_rotvec(x[3:6])*base).as_quat()[[3, 0, 1, 2]]; q[7:22] = x[6:]; q[arm] = arms; return q
        def res(x):
            fk(un(x)); o = []
            for c, b in enumerate(F): o += list(100*(sole(b)-st[c])); o += list((25*(M(b)-Z(sy[c]))).ravel())
            o += list(60*(d.subtree_com[1][:2]-com[i])); o += list((12*(M('torso_link')-tT)).ravel()); o += [40*(X('torso_link')[2]-tz)]
            o += list(3*x[3:6]); o += list(.03*(x[6:]-prev[7:22])); o += list(.02*(x[6:]-(q0*(1-turn)+q1*turn)[7:22]))
            return o
        bl, bh = np.r_[[-3, -3, .3], [-.5]*3, lo[7:22]], np.r_[[3, 3, 1.], [.5]*3, hi[7:22]]
        for s_ in (0, 6): bl[6+s_+5] = max(bl[6+s_+5], -.24); bh[6+s_+5] = min(bh[6+s_+5], .24)
        rv = (R.from_quat(prev[[4, 5, 6, 3]])*base.inv()).as_rotvec()
        s = least_squares(res, np.clip(np.r_[prev[:3], rv, prev[7:22]], bl+1e-5, bh-1e-5), bounds=(bl, bh), max_nfev=12 if i <= S+12 else 2)
        prev = un(s.x); Q[i] = prev
    Q[S:] = q1                                         # exact, motionless end pose
    def mix(a_, b_, w):
        o = (1-w)*a_+w*b_; o[3:7] = a_[3:7]*(1-w)+b_[3:7]*w*np.sign(a_[3:7]@b_[3:7]); o[3:7] /= np.linalg.norm(o[3:7]); return o
    for i in range(S-6, S): Q[i] = mix(Q[i], q1, s5(i, S-6, S))
    Q[:, 7:] = gaussian_filter1d(Q[:, 7:], 1., axis=0, mode='nearest')
    act_ = wrench_zmp(Q); ex = np.array([max((support(i, targets(i)[1], targets(i)[0])@np.r_[act_[i, :2], 1]).max(), -1) for i in range(N)])
    print(f'loop {it}: outside cm max {100*ex.max():.1f} at {ex.argmax()}, frames>0 {(ex > 0).sum()}, friction {act_[:, 3].max():.2f}, Fz {act_[:, 2].min():.0f}-{act_[:, 2].max():.0f}', flush=True)
    if best is None or ex.clip(0).sum() < best[0]: best = (ex.clip(0).sum(), Q.copy(), com.copy(), zmp.copy())
    off += .7*(gaussian_filter1d(act_[:, :2]-zmp-off, 1., axis=0)); prev = q0.copy()
_, Q, com, zmp = best
np.savez_compressed(a.out, qpos=Q, t=k*dt, contact=contact, source_frames=k.astype(float))
# --- checks --------------------------------------------------------------------------
rec = []; clear = []; worst = None
for i in range(N):
    fk(Q[i]); T = M('torso_link'); rec.append([*sole(F[0]), *sole(F[1]), *(X('torso_link')+.4*T[:, 2]), np.degrees(np.arccos(min(1, T[2, 2]))), *d.subtree_com[1][:2], *X('left_wrist_yaw_link')])
    if i <= S+5 and i % 2 == 0:
        ds = [(mujoco.mj_geomDistance(m, d, int(x), int(y), .05, None), m.body(m.geom_bodyid[x]).name, m.body(m.geom_bodyid[y]).name) for x, y in ik.collision]; c = min(ds); clear.append((round(1000*c[0], 1), i, c[1], c[2]))
r = np.array(rec); v = np.linalg.norm(np.diff(r[:, 12:15], axis=0), axis=1)/dt; jv = np.abs(np.diff(Q[:, 7:], axis=0))/dt
from kime_metric import reference_stop
print(json.dumps(dict(right_foot_slide_mm=round(1000*np.ptp(r[:, 3:5], axis=0).max(), 1), left_lift_cm=round(100*r[:, 2].max(), 1), head_height_range_cm=[round(100*float(r[t, 8]), 1) for t in (0, 10, 20, 30, 40, 50, S, N-1)],
    tilt_max=round(r[:, 9].max(), 1), com_err_mm=round(1000*np.linalg.norm(r[:, 10:12]-com, axis=1).max(), 1), zmp_err_cm_single=round(100*np.linalg.norm(zmp[LO+1:LD]-sR, axis=1).max(), 1),
    hand_peak=round(v.max(), 2), hand_stop_frame=reference_stop(r[:, 12:15]), joint_vel_max=[round(jv.max(), 1), m.joint(1+int(jv.max(0).argmax())).name], min_clear=sorted(clear)[:3])))
