"""CMU ASF/AMC FK and CPU-only G1 retarget/replay experiment."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ.setdefault('MUJOCO_GL','osmesa')
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
ROOT=Path(__file__).resolve().parents[1]

def load():
    text=(ROOT/'data/135.asf').read_text()
    bones={}
    for block in text.split(':bonedata')[1].split(':hierarchy')[0].split('begin')[1:]:
        b={}
        for line in block.splitlines():
            w=line.split()
            if w and w[0] in ('name','direction','length','axis','dof'): b[w[0]]=w[1:]
        name=b['name'][0]
        bones[name]={'v':np.array(b['direction'],float)*float(b['length'][0])*0.0254/0.45,
                     'C':R.from_euler('xyz',np.array(b['axis'][:3],float),degrees=True).as_matrix(),
                     'dof':b.get('dof',[])}
    hierarchy={}
    for line in text.split(':hierarchy')[1].splitlines():
        w=line.split()
        if w and w[0] not in ('begin','end'): hierarchy[w[0]]=w[1:]
    frames=[]
    for line in (ROOT/'data/135_06.amc').read_text().splitlines():
        w=line.split()
        if not w or line.startswith(('#',':')):continue
        if len(w)==1: frames.append({})
        else:frames[-1][w[0]]=np.array(w[1:],float)
    # CMU x-left, y-up, z-forward -> MuJoCo x-forward, y-left, z-up.
    T=np.array([[0,0,1],[1,0,0],[0,1,0]])
    positions=[]; rotations=[]
    for f in frames:
        p={'root':f['root'][:3]*0.0254/0.45};rot={'root':R.from_euler('xyz',f['root'][3:],degrees=True).as_matrix()}
        def walk(parent):
            for child in hierarchy.get(parent,[]):
                b=bones[child]; a=np.zeros(3)
                for d,v in zip(b['dof'],f.get(child,[])): a['xyz'.index(d[1])]=v
                rot[child]=rot[parent]@b['C']@R.from_euler('xyz',a,degrees=True).as_matrix()@b['C'].T
                p[child]=p[parent]+rot[child]@b['v']
                walk(child)
        walk('root')
        positions.append({k:T@v for k,v in p.items()});rotations.append({k:T@v@T.T for k,v in rot.items()})
    return bones,hierarchy,positions,rotations

def survey():
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    bones,h,p,r=load()
    fig=plt.figure(figsize=(18,12))
    for i,frame in enumerate(range(0,1441,60)):
        ax=fig.add_subplot(5,5,i+1,projection='3d');pts=p[frame];origin=pts['root']
        for par,children in h.items():
            for c in children:
                a,b=pts[par]-origin,pts[c]-origin
                ax.plot(*np.array([a,b]).T,color=('red' if c.startswith('l') else 'blue'),lw=2)
        ax.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1),title=f'{frame+1} / {frame/120:.2f}s')
        ax.view_init(15,45);ax.set_box_aspect((1,1,1));ax.set_axis_off()
    fig.tight_layout();fig.savefig(ROOT/'work/source_montage.png',dpi=130)
    np.savez_compressed(ROOT/'work/source_fk.npz',**{k:np.array([f[k] for f in p]) for k in p[0]})


def unit(v):
    return v/max(np.linalg.norm(v),1e-12)

def frame_xz(x,z):
    x=unit(x);y=unit(np.cross(z,x));z=np.cross(x,y)
    return np.column_stack((x,y,z))

def retarget():
    import mujoco
    from scipy.optimize import least_squares
    _,_,pos,rot=load()
    m=mujoco.MjModel.from_xml_path(str(ROOT/'data/unitree_g1/scene.xml'))
    d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,0);mujoco.mj_forward(m,d)
    names=[m.joint(i).name for i in range(1,m.njnt)]
    assert m.nu==29 and m.nq==36 and m.neq==0
    ids={m.body(i).name:i for i in range(m.nbody)}
    def xyz(name):return d.xpos[ids[name]]
    pairs=[];ratios={}
    for side,s in [('left','l'),('right','r')]:
        for a,b,ha,hb in [('hip_roll_link','knee_link','hipjoint','femur'),
                          ('knee_link','ankle_roll_link','femur','tibia'),
                          ('shoulder_roll_link','elbow_link','clavicle','humerus'),
                          ('elbow_link','wrist_yaw_link','humerus','wrist')]:
            aa,bb=f'{side}_{a}',f'{side}_{b}'
            length=np.linalg.norm(xyz(bb)-xyz(aa))
            human=np.linalg.norm(pos[0][s+hb]-pos[0][s+ha])
            ratios[f'{side}_{a}_to_{b}']={'robot_m':float(length),'human_m':float(human),'ratio':float(length/human)}
            pairs.append((aa,bb,s+ha,s+hb,length))
    legscale=np.mean([v['ratio'] for k,v in ratios.items() if 'hip_roll' in k or 'knee_link_to' in k])
    footgeoms=[i for i in range(m.ngeom) if m.geom_type[i]==mujoco.mjtGeom.mjGEOM_SPHERE and 'ankle_roll' in m.body(m.geom_bodyid[i]).name]
    lo,hi=m.jnt_range[1:].T
    prev=d.qpos[7:].copy();qall=[];err=[];opt=[];targets=[]
    # 1-based frames 217..445, inclusive, every 4 frames = 30 Hz.
    frames=np.arange(216,445,4)
    for index,f in enumerate(frames):
        p=pos[f];r=rot[f]
        d.qpos[:3]=legscale*(p['root']-pos[frames[0]]['root']);d.qpos[2]=.78
        d.qpos[3:7]=R.from_matrix(r['root']).as_quat()[[3,0,1,2]]
        targetvec=[unit(p[hb]-p[ha])*length for aa,bb,ha,hb,length in pairs]
        orientations=[]
        for side,s in [('left','l'),('right','r')]:
            foot=frame_xz(p[s+'toes']-p[s+'foot'],r[s+'foot'][:,2])
            hand=frame_xz(p[s+'hand']-p[s+'wrist'],r[s+'hand'][:,2])
            orientations.extend([(side+'_ankle_roll_link',foot,.10),(side+'_wrist_yaw_link',hand,.075)])
        def residual(q,regularize=True):
            d.qpos[7:]=q;mujoco.mj_forward(m,d)
            out=[4*((xyz(bb)-xyz(aa))-v) for (aa,bb,ha,hb,length),v in zip(pairs,targetvec)]
            for body,target,w in orientations:
                actual=d.xmat[ids[body]].reshape(3,3)
                out.append(w*(actual-target).ravel())
            out.append(.2*(d.xmat[ids['torso_link']].reshape(3,3)-r['thorax']).ravel())
            if regularize:out.append(.012*(q-prev))
            return np.concatenate(out)
        sol=least_squares(residual,np.clip(prev,lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=65,ftol=2e-6,xtol=2e-6,gtol=2e-6)
        residual(sol.x)
        # Geometric floor alignment only: lowest collision sphere is 1 mm above floor.
        floor=min(d.geom_xpos[i,2]-m.geom_size[i,0] for i in footgeoms)
        d.qpos[2]+=.001-floor;mujoco.mj_forward(m,d)
        errors=[np.linalg.norm((xyz(bb)-xyz(aa))-v) for (aa,bb,ha,hb,length),v in zip(pairs,targetvec)]
        err.append(errors);qall.append(d.qpos.copy());prev=sol.x.copy();opt.append({'nfev':sol.nfev,'success':bool(sol.success)})
        targets.append(np.array(targetvec))
        if index%15==0: print(f'IK {index+1}/{len(frames)} mean segment error={np.mean(errors)*1000:.1f} mm',flush=True)
    qall=np.array(qall);err=np.array(err)
    hits=[]
    for j,name in enumerate(names):
        dist=np.minimum(qall[:,j+7]-lo[j],hi[j]-qall[:,j+7]);ii=np.where(dist<np.deg2rad(.5))[0]
        if len(ii):hits.append({'joint':name,'samples':len(ii),'fraction':len(ii)/len(frames),'first_source_frame':int(frames[ii[0]]+1),'last_source_frame':int(frames[ii[-1]]+1),'min_deg':float(np.rad2deg(qall[:,j+7].min())),'max_deg':float(np.rad2deg(qall[:,j+7].max())),'limits_deg':np.rad2deg([lo[j],hi[j]]).tolist()})
    meta={'source_frames':len(pos),'source_fps':120,'clip_first_frame':int(frames[0]+1),'clip_last_frame':int(frames[-1]+1),'clip_start_s':frames[0]/120,'clip_end_s':frames[-1]/120,'clip_duration_s':(frames[-1]-frames[0])/120,'fps':30,'samples':len(frames),'joint_names':names,'ratios':ratios,'root_translation_scale':float(legscale),'mean_segment_error_mm':float(err.mean()*1000),'max_segment_error_mm':float(err.max()*1000),'joint_limit_hits_half_degree':hits,'optimizer_successes':sum(x['success'] for x in opt),'solver':opt}
    np.savez_compressed(ROOT/'work/retarget.npz',qpos=qall,source_frames=frames+1,t=np.arange(len(frames))/30,segment_errors_m=err,targets=targets)
    (ROOT/'work/retarget_metrics.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('retarget complete',flush=True)

if __name__=="__main__":
    import sys
    {"survey":survey,"retarget":retarget}[sys.argv[1] if len(sys.argv)>1 else "survey"]()
