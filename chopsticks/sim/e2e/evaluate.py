"""Single-process end-to-end evaluation; truth only flows into the trace scorer."""
import os
import sys
import time
import resource
from pathlib import Path
import json
sys.addaudithook(lambda event,args: (_ for _ in ()).throw(RuntimeError('network disabled'))
                if event in ('socket.connect','socket.getaddrinfo','socket.sendto') else None)
from common import prepare_cv, env_for, frame
prepare_cv()
import numpy as np
from controller import Capture, ACQUIRE, PAUSE
from servo import STEPS
from vision5 import detect
from core import *

OUT = Path('work/e2e')


def guard():
    threads = len(os.listdir('/proc/self/task'))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    size = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    assert threads <= 2 and rss*1024 < 6_000_000_000 and size < 500_000_000, (threads,rss,size)
    return dict(threads=threads, peak_rss_kib=rss, output_bytes=size)


def new_controller(e,xy,color,bridge=False):
    from bridge import BridgeCapture
    cls=BridgeCapture if bridge else Capture
    return cls(np.array(xy),color,e.home.copy(),e.home_yaw,e.start.copy(),
                   e.offset.copy(),e.closed.copy(),e.stroke.copy())


def held_for_score(e):
    rods = [e.model.geom(n).id for n in ('A','B')]
    touched = np.zeros((len(e.ids),2),bool)
    lookup = {int(e.model.body_geomadr[b]):j for j,b in enumerate(e.ids)}
    for contact in e.data.contact:
        if contact.dist > .0001: continue
        a,b = map(int,contact.geom)
        for bean,rod in ((a,b),(b,a)):
            if bean in lookup and rod in rods:
                touched[lookup[bean],rods.index(rod)] = True
    return touched.all(axis=1)


def observation(e,text):
    from policy4 import CAMS, STATE
    obs = {key:frame(e,key.split('.')[-1]).copy() for key in CAMS}
    obs.update({STATE:e.data.qpos[:32].astype(np.float32).copy(),'task':text})
    return obs


def stream(e,policy,text,kind,until,calls,seed,color):
    exp = Expansion(e.hand_goal.copy())
    while e.steps < until:
        k = e.steps
        n = min(10,(until-k)//5)
        write_json(OUT/'progress.json',dict(seed=seed,color=color,step=k,kind=kind,text=text,status='inference'))
        chunk,info = policy(observation(e,text),kind,seed*1000+color*10000+k)
        calls.append(dict(step=k,kind=kind,text=text,**info,**guard()))
        print('inference',seed,color,k,kind,round(info['seconds'],3),flush=True)
        yield from exp.expand(chunk,n)


def measure(c,e,k):
    cam = e.data.camera('wrist')
    tips = np.array([e.data.site(n).xpos for n in ('tipA','tipB')])
    rods = np.array([e.data.geom(n).xpos for n in ('A','B')])
    args = (frame(e,'wrist'),cam.xpos.copy(),cam.xmat.reshape(3,3).copy(),
            e.model.cam_fovy[cam.id],tips,rods)
    if k == ACQUIRE+PAUSE: c.finish_recenter()
    local = (tips-args[1]) @ args[2]
    f = 112/np.tan(np.deg2rad(args[3]/2))
    uv = 111.5+local[:,:2]/local[:,2:]*[-f,f]
    # Capture's 21x21 endpoint fit requires a complete image neighbourhood.
    # Reject an unusable robot view, as a missing image estimate; never use truth.
    if not (np.isfinite(uv).all() and (local[:,2]<0).all() and (uv>=10).all() and (uv<=213).all()):
        if k == ACQUIRE:
            c.coarse_origin = c.pick_xy.copy()
            c.coarse_delta = np.zeros(2)
        if k == ACQUIRE+PAUSE: c.hover = tips.mean(0)
        return dict(step=k,phase='wide' if k==ACQUIRE else 'fine',used=False,rejected='endpoint-outside-fit-area')
    if k == ACQUIRE: return c.acquire(*args)
    return dict(c.refine(k-PAUSE,*args),step=k,phase='fine')


def trial(task,mode,policy,config,dry=False):
    begin = time.monotonic()
    e = env_for(task['seed'])
    row = dict(**task,mode=mode,calls=[],observations=[],seams=[])
    import mujoco as mj
    substeps = []
    try:
        e.reset(seed=task['seed'],options={'instruction':task['task']})
        initial_quat=e.gquat.copy()
        color = color_from_text(task['task'])
        assert color == task['color']
        rgb = frame(e,'overview').copy()
        row.update(rgb=__import__('hashlib').sha256(rgb.tobytes()).hexdigest())
        # Truth below is retained only by the harness for score and audit.
        initial_xyz = e.data.xpos[e.ids].copy()
        colors = e.colors.copy()
        def record_substep(m,d):
            if d.qpos.ctypes.data == e.data.qpos.ctypes.data and (68<=e.steps<=72 or 178<=e.steps<=187):
                substeps.append(np.r_[e.steps,d.time,d.ctrl.copy(),e.prevq.copy()])
        mj.set_mjcb_control(record_substep)
        e.matches = colors == color
        row.update(colors=colors.tolist(), initial_xyz=initial_xyz.tolist())
        qpos = [e.data.qpos.copy()]
        tips = [e.midpoint().copy()]
        xyz,actions,ctrls,nominal,actors,held = [],[],[],[],[],[]
        approach_text = instruction(COLORS[(color+1)%3]) if mode == 'wrong' else task['task']
        row['approach_text'] = approach_text
        c = None
        if mode == 'centroid' or dry:
            dets = detect(rgb)
            centroid = np.array([d[1] for d in dets]).mean(0)
            assert len(dets)>0 and np.isfinite(centroid).all()
            row.update(centroid=centroid.tolist(), detections=len(dets))
            c = new_controller(e,centroid,color)
            approach = None
        else:
            kind = 'point' if mode in ('point','wrong') else 'run3'
            approach = iter(stream(e,policy,approach_text,kind,APPROACH,row['calls'],task['seed'],color))
        carry = None
        while e.steps < END:
            k = e.steps
            if k == APPROACH:
                row['approach_end_xyz'] = e.midpoint().tolist()
                # Anchor is measured robot tip xy, never inferred from simulator beans.
                c = new_controller(e,e.midpoint()[:2].copy(),color,config.get('pose_bridge',False))
                row['controller_anchor'] = c.anchor.tolist()
                if config.get('pose_bridge',False):
                    from home_env import yaw_quat
                    hover_quat=yaw_quat(np.deg2rad(c.yaw)-e.home_yaw,initial_quat)
                    c.begin_bridge(e.goal.copy(),e.hand_goal.copy(),e.gquat.copy(),hover_quat)
            if k == RELEASE:
                row['held_at_release'] = np.flatnonzero(held_for_score(e)).tolist()
                hold = np.r_[np.zeros(6),e.hand_goal.copy()]
            if APPROACH <= k < RELEASE and (k == ACQUIRE or k-PAUSE in STEPS and k >= ACQUIRE+PAUSE):
                row['observations'].append(measure(c,e,k))
            if k < APPROACH:
                a = c.action(k,e.goal.copy(),e.hand_goal.copy(),e.midpoint()) if approach is None else next(approach)
                actor = 'controller' if mode == 'centroid' or dry else 'SmolVLA'
            elif k < RELEASE or dry:
                if config.get('pose_bridge',False): c.command_quat=e.gquat.copy()
                a = c.action(k,e.goal.copy(),e.hand_goal.copy(),e.midpoint())
                actor = 'controller'
            else:
                if carry is None:
                    carry = iter(stream(e,policy,task['task'],'run3',END,row['calls'],task['seed'],color))
                a = next(carry)
                actor = 'SmolVLA'
                blend = config.get('blend_steps',0)
                if k < RELEASE+blend:
                    u = (k-RELEASE+1)/blend
                    alpha = u*u*u*(10+u*(-15+6*u))
                    a = ((1-alpha)*hold+alpha*a).astype(np.float32)
                    actor = 'mixed'
            before_ctrl = e.data.ctrl.copy()
            if k in (APPROACH,RELEASE):
                seam = dict(step=k,**jumps(actions[-1],a))
            _,_,term,trunc,info = e.step(a)
            assert not any(w.number for w in e.data.warning) and np.isfinite(e.data.qpos).all()
            if k in (APPROACH,RELEASE):
                seam.update(jumps(actions[-1],a,before_ctrl,e.data.ctrl.copy()))
                seam['arm_joint_target_delta7'] = (e.prevq-nominal[-1]).tolist()
                row['seams'].append(seam)
            actions.append(a.copy()); ctrls.append(e.data.ctrl.copy()); nominal.append(e.prevq.copy())
            xyz.append(e.data.xpos[e.ids].copy()); qpos.append(e.data.qpos.copy()); tips.append(e.midpoint().copy()); actors.append(actor)
            held.append(held_for_score(e))
            if term or trunc:
                assert term and not trunc
                break
        result = score(xyz,colors,color)
        assert result['success'] == bool(info['success'])
        row.update(**result,reason=info['failure_reason'],steps=e.steps,wall_seconds=time.monotonic()-begin,**guard())
        grasped = any(colors[j] == color for j in row.get('held_at_release',[]))
        row['correct_held_at_release'] = grasped
        row['failure_phase'] = None if result['success'] else 'after_grasp' if grasped or result['correct_lift'] else 'before_grasp'
        row['substep_seams'] = {str(k):substep_jumps(substeps,k) for k in (APPROACH,RELEASE)}
        row['timeline'] = timeline(mode,e.steps,config.get('blend_steps',0))
        distances = np.linalg.norm(np.diff(tips,axis=0),axis=1)
        smol = np.array(actors) == 'SmolVLA'
        mixed = np.array(actors) == 'mixed'
        row.update(smol_time_s=float(smol.sum()*.02),smol_time_fraction=float(smol.mean()),
                   mixed_time_s=float(mixed.sum()*.02),mixed_tip_distance_mm=float(distances[mixed].sum()*1000),
                   tip_distance_mm=float(distances.sum()*1000), smol_tip_distance_mm=float(distances[smol].sum()*1000),
                   smol_distance_fraction=float(distances[smol].sum()/max(distances.sum(),1e-12)),
                   recenter_mm=float(np.linalg.norm(c.coarse_delta)*1000) if hasattr(c,'coarse_delta') else None)
        return row,dict(xyz=np.array(xyz),qpos=np.array(qpos),tips=np.array(tips),actions=np.array(actions),
                        ctrl=np.array(ctrls),nominal=np.array(nominal),actors=np.array(actors),held=np.array(held),substeps=np.array(substeps))
    finally:
        mj.set_mjcb_control(None)
        e.close()


def main(stage):
    folder = OUT/stage
    print('starting',stage,'no-model' if stage=='dry' else 'model-pending',flush=True)
    config = json.loads((OUT/('frozen.json' if stage=='final' else 'candidate.json')).read_text()) if stage != 'dry' else dict(blend_steps=0)
    if stage != 'dry':
        assert Path('work/carry/report.md').exists()
        for p,h in config['hashes'].items(): assert sha(p) == h,p
    schedule = config['tasks'] if stage == 'final' else config.get('dev_tasks',tasks('dev',1))
    modes = MODES if stage != 'dry' else ('centroid',)
    pending = []
    for task in schedule:
        for mode in modes:
            p=folder/f"trial-{task['i']:02}-{mode}.npz"
            if p.exists():
                r,_=read_trial(p)
                assert all(r[k]==v for k,v in task.items()) and r['mode']==mode
            else: pending.append(p)
    if not pending:
        assert 'torch' not in sys.modules
        if not (folder/'done.json').exists():
            write_json(folder/'done.json',dict(completed=True,model_loaded_on_resume=False,**guard()))
        print('all trials already committed; no model loaded',flush=True)
        return
    if stage != 'dry':
        # Keep the inherited environment at 2. Retire NumPy's idle BLAS
        # worker so torch's 2-thread OpenMP team has its single worker slot.
        from runtime import retire_numpy_worker
        retire_numpy_worker()
        from policy import Policy
        policy = Policy()
        print('loaded one SmolVLA',guard(),flush=True)
    else: policy = None
    for task in schedule:
        for mode in modes:
            path = folder/f"trial-{task['i']:02}-{mode}.npz"
            if path.exists():
                row,_ = read_trial(path)
                assert all(row[k]==v for k,v in task.items()) and row['mode']==mode
                continue
            row,arrays = trial(task,mode,policy,config,dry=stage=='dry')
            save_trial(path,row,**arrays)
            print(task['i'],task['seed'],mode,row['success'],row['outcome'],round(row['wall_seconds'],2),guard(),flush=True)
    write_json(folder/'done.json',dict(completed=True,**guard()))

if __name__ == '__main__': main(sys.argv[1])
