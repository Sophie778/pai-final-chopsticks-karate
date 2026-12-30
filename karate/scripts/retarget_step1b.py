"""Contact-aware CPU retargeting; keep all step1 artifacts unchanged."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','LP_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('MUJOCO_GL','egl')
from step1 import ROOT, load, unit
import json
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as R, Slerp

OUT=ROOT/'work'


def runs(mask):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))


def infer_contacts(pos, frames):
    # Foot midpoint, in world coordinates; central derivative at native 120 Hz.
    feet=np.array([[(p[s+'foot']+p[s+'toes'])/2 for s in 'lr'] for p in pos])
    speed=np.linalg.norm(np.gradient(feet,1/120,axis=0),axis=2)[frames]
    height=feet[frames,:,2]
    baseline=np.percentile(height,10,axis=0)
    contact=(height<=baseline+.040)&(speed<=.45)
    # Bridge one sampled impact/noise outlier between two contact samples.
    raw=contact.copy()
    contact[1:-1]|=raw[:-2]&raw[2:]
    assert contact.any(axis=1).all(), 'Unexpected flight phase; inspect source.'
    return feet[frames], contact, speed, baseline


def save_50hz(q, times, contact):
    t50=np.arange(96)/50 # inclusive 0..1.9 s
    q50=np.column_stack([np.interp(t50,times,q[:,j]) for j in range(36)])
    q50[:,3:7]=Slerp(times,R.from_quat(q[:,[4,5,6,3]]))(t50).as_quat()[:,[3,0,1,2]]
    left=np.clip(np.searchsorted(times,t50,side='right')-1,0,len(times)-1)
    right=np.minimum(left+1,len(times)-1)
    # Inside a takeoff/landing interval the interpolated foot is moving.
    c50=contact[left]&contact[right]
    exact=np.isclose(t50,times[left],rtol=0,atol=1e-10)
    c50[exact]=contact[left[exact]]
    np.savez_compressed(OUT/'retarget_v2_50hz.npz',qpos=q50,t=t50,contact=c50.astype(np.uint8),source_frames=217+120*t50)


class Retarget:
    def __init__(self):
        self.old=np.load(OUT/'retarget.npz')
        self.frames=self.old['source_frames'].astype(int)-1
        self.t=self.old['t']
        _,_,self.pos,self.rot=load()
        self.m=m=mujoco.MjModel.from_xml_path(str(ROOT/'data/unitree_g1/scene.xml'))
        self.d=d=mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m,d,0);mujoco.mj_forward(m,d)
        self.ids={m.body(i).name:i for i in range(m.nbody)}
        self.footids=[self.ids[s+'_ankle_roll_link'] for s in ('left','right')]
        self.pairs=[]
        for side,s in [('left','l'),('right','r')]:
            for a,b,ha,hb in [('hip_roll_link','knee_link','hipjoint','femur'),('knee_link','ankle_roll_link','femur','tibia'),('shoulder_roll_link','elbow_link','clavicle','humerus'),('elbow_link','wrist_yaw_link','humerus','wrist')]:
                aa,bb=self.ids[f'{side}_{a}'],self.ids[f'{side}_{b}']
                length=np.linalg.norm(d.xpos[bb]-d.xpos[aa])
                self.pairs.append((aa,bb,s+ha,s+hb,length, .5 if 'hip' in a or 'knee' in a else 4.))
        meta=json.loads((OUT/'retarget_metrics.json').read_text())
        self.scale=meta['root_translation_scale']
        human,self.contact,self.source_speed,self.baseline=infer_contacts(self.pos,self.frames)
        self.human=human
        self.targetfoot=self.scale*(human-np.array(self.pos[self.frames[0]]['root']))
        self.targetfoot[:,:,2]=.001
        self.targetrot=np.zeros((len(self.frames),2,3,3))
        self.anchors=[]
        for k,s in enumerate('lr'):
            headings=np.unwrap([np.arctan2(*(self.pos[f][s+'toes']-self.pos[f][s+'foot'])[[1,0]]) for f in self.frames])
            yaw=headings.copy()
            for a,b in runs(self.contact[:,k]):
                xy=np.median(self.targetfoot[a:b,k,:2],axis=0)
                self.targetfoot[a:b,k,:2]=xy
                yaw[a:b]=np.median(headings[a:b])
                self.anchors.append({'side':s,'start':int(a),'end_exclusive':int(b),'xy_m':xy.tolist(),'yaw_rad':float(yaw[a])})
            for a,b in runs(~self.contact[:,k]):
                assert a>0 and b<len(self.t)
                w=np.linspace(0,1,b-a+2)[1:-1]
                original=self.scale*(human-np.array(self.pos[self.frames[0]]['root']))
                correction0=self.targetfoot[a-1,k,:2]-original[a-1,k,:2]
                correction1=self.targetfoot[b,k,:2]-original[b,k,:2]
                self.targetfoot[a:b,k,:2]=original[a:b,k,:2]+(1-w[:,None])*correction0+w[:,None]*correction1
                base=(1-w)*human[a-1,k,2]+w*human[b,k,2]
                lift=np.maximum(self.scale*(human[a:b,k,2]-base),.012*np.sin(np.pi*w))
                self.targetfoot[a:b,k,2]=.001+lift
                yaw[a:b]=(1-w)*yaw[a-1]+w*yaw[b]
            self.targetrot[:,k]=R.from_euler('z',yaw[:,None]).as_matrix()
        self.targets=[]
        for f in self.frames:
            self.targets.append([unit(self.pos[f][hb]-self.pos[f][ha])*length for aa,bb,ha,hb,length,w in self.pairs])
        self.targets=np.array(self.targets)
        # Same-body and parent-child contacts are disabled by MuJoCo by default.
        active=np.flatnonzero((m.geom_contype|m.geom_conaffinity)!=0)
        excluded=set(map(int,m.exclude_signature))
        collision=[]
        for j,g1 in enumerate(active):
            b1=int(m.geom_bodyid[g1]);w1=int(m.body_weldid[b1])
            if b1==0:continue
            for g2 in active[j+1:]:
                b2=int(m.geom_bodyid[g2]);w2=int(m.body_weldid[b2])
                if b2==0 or w1==w2:continue
                if int(m.body_weldid[m.body_parentid[w1]])==w2 or int(m.body_weldid[m.body_parentid[w2]])==w1:continue
                if ((min(b1,b2)<<16)+max(b1,b2)) in excluded:continue
                if not ((m.geom_contype[g1]&m.geom_conaffinity[g2]) or (m.geom_contype[g2]&m.geom_conaffinity[g1])):continue
                collision.append((g1,g2))
        self.collision=np.array(collision)
        self.bounds=(np.r_[[-3,-3,.35],m.jnt_range[1:,0]],np.r_[[3,3,1.1],m.jnt_range[1:,1]])
        self.sole=np.array([.035,0,-.035]) # mean of the four sphere bottoms, foot coordinates
        self.nres=len(self.residual(self.pack(self.old['qpos'])[0],0))

    @staticmethod
    def pack(q):return np.c_[q[:,:3],q[:,7:]]

    def unpack(self,x,i):
        return np.r_[x[:3],self.old['qpos'][i,3:7],x[3:]]

    def residual(self,x,i,root_rotation=None,foot_orientation_weight=10):
        m,d=self.m,self.d
        d.qpos[:]=self.unpack(x,i)
        if root_rotation is not None:
            d.qpos[3:7]=(R.from_rotvec(root_rotation)*R.from_quat(self.old['qpos'][i,[4,5,6,3]])).as_quat()[[3,0,1,2]]
        mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)
        out=[]
        for (aa,bb,ha,hb,length,w),v in zip(self.pairs,self.targets[i]):
            out.extend(w*((d.xpos[bb]-d.xpos[aa])-v))
        for k,bid in enumerate(self.footids):
            actual=d.xmat[bid].reshape(3,3)
            out.extend(100*(d.xpos[bid]+actual@self.sole-self.targetfoot[i,k]))
            out.extend((foot_orientation_weight*(actual-self.targetrot[i,k])).ravel())
            # Preserve original geometric hand orientation at a low weight.
            s='lr'[k];p=self.pos[self.frames[i]];r=self.rot[self.frames[i]]
            from step1 import frame_xz
            hand=frame_xz(p[s+'hand']-p[s+'wrist'],r[s+'hand'][:,2])
            out.extend((.075*(d.xmat[self.ids[('left','right')[k]+'_wrist_yaw_link']].reshape(3,3)-hand)).ravel())
        out.extend((.20*(d.xmat[self.ids['torso_link']].reshape(3,3)-self.rot[self.frames[i]]['thorax'])).ravel())
        out.extend(.25*(x[:3]-self.old['qpos'][i,:3]))
        # Cheap sphere bounds, followed by exact MuJoCo signed collision distance.
        g1,g2=self.collision.T
        near=np.linalg.norm(d.geom_xpos[g1]-d.geom_xpos[g2],axis=1)<m.geom_rbound[g1]+m.geom_rbound[g2]+.008
        penalties=np.zeros(len(g1))
        for j in np.flatnonzero(near):
            dist=mujoco.mj_geomDistance(m,d,int(g1[j]),int(g2[j]),.008,None)
            penalties[j]=80*max(.003-dist,0)
        out.extend(penalties)
        # Prevent swing soles crossing the floor, including between contact intervals.
        for k,bid in enumerate(self.footids):
            geoms=np.flatnonzero((m.geom_bodyid==bid)&(m.geom_type==mujoco.mjtGeom.mjGEOM_SPHERE))
            out.extend(100*np.minimum(d.geom_xpos[geoms,2]-m.geom_size[geoms,0],0))
        return np.array(out)

    def refine_ankles(self,q,hard=False):
        """Reserve ankle-roll range while retaining the temporally refined path."""
        x=self.pack(q);reference=x.copy();lo,hi=[b.copy() for b in self.bounds]
        indices=[int(self.m.joint(s+'_ankle_roll_joint').qposadr[0])-4 for s in ('left','right')]
        if hard:
            lo[indices]=-np.deg2rad(14);hi[indices]=np.deg2rad(14)
            x=np.c_[x,np.zeros((len(x),3))]
            lo=np.r_[lo,[-.20,-.20,-.44]];hi=np.r_[hi,[.20,.20,.44]]
            reference=x.copy()
        result=[]
        for i in range(len(x)):
            # The existing trajectory supplies the neighbor curvature target.
            target=reference[i] if i in (0,len(x)-1) else (reference[i-1]+reference[i+1])/2
            def residual(z):
                roll=z[indices]
                margin=2*(np.maximum(roll-np.deg2rad(12),0)+np.minimum(roll+np.deg2rad(12),0))
                tracking=self.residual(z[:32],i,z[32:] if hard else None,50 if hard else 10)
                return np.r_[tracking,margin,.20*(z-target),.5*z[32:]]
            sol=least_squares(residual,np.clip(x[i],lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=60,ftol=1e-7,xtol=1e-7,gtol=1e-7)
            x[i]=sol.x;result.append({'nfev':sol.nfev,'success':bool(sol.success)})
            if i%10==0:print(f'ankle margin {i+1}/58',flush=True)
        q=np.array([self.unpack(z[:32],i) for i,z in enumerate(x)])
        if hard:
            for i,z in enumerate(x):
                q[i,3:7]=(R.from_rotvec(z[32:])*R.from_quat(self.old['qpos'][i,[4,5,6,3]])).as_quat()[[3,0,1,2]]
        return q,result

    def solve(self):
        x=self.pack(self.old['qpos']);lo,hi=self.bounds
        for i in range(len(x)):
            start=x[i] if i==0 else x[i-1]
            sol=least_squares(lambda z:self.residual(z,i),np.clip(start,lo+1e-6,hi-1e-6),bounds=(lo,hi),max_nfev=100,ftol=1e-7,xtol=1e-7,gtol=1e-7)
            x[i]=sol.x
            if i%10==0:print(f'contact IK {i+1}/58 cost={sol.cost:.6f} nfev={sol.nfev}',flush=True)
        # Joint time refinement: local acceleration penalty, no smoothing of time/phase.
        # The original movement targets remain present at every sample, including stops.
        n=len(x);dim=x.shape[1]
        sparsity=lil_matrix((n*self.nres+(n-2)*dim,n*dim),dtype=int)
        for i in range(n):sparsity[i*self.nres:(i+1)*self.nres,i*dim:(i+1)*dim]=1
        for i in range(n-2):sparsity[n*self.nres+i*dim:n*self.nres+(i+1)*dim,i*dim:(i+3)*dim]=1
        def batch(z):
            xx=z.reshape(n,dim)
            tracking=np.concatenate([self.residual(xx[i],i) for i in range(n)])
            acceleration=np.diff(xx,n=2,axis=0)*np.r_[[.5,.5,.5],np.full(29,.20)]
            return np.r_[tracking,acceleration.ravel()]
        print('temporal refinement',flush=True)
        sol=least_squares(batch,x.ravel(),bounds=(np.tile(lo,n),np.tile(hi,n)),jac_sparsity=sparsity.tocsr(),max_nfev=35,ftol=1e-6,xtol=1e-6,gtol=1e-6,verbose=2)
        x=sol.x.reshape(n,dim)
        q=np.array([self.unpack(z,i) for i,z in enumerate(x)])
        q,margin_results=self.refine_ankles(q)
        q,buffer_results=self.refine_ankles(q,hard=True)
        # Quaternion hemisphere continuity; source rotations are otherwise unchanged.
        for i in range(1,len(q)):
            if q[i,3:7]@q[i-1,3:7]<0:q[i,3:7]*=-1
        np.savez_compressed(OUT/'retarget_v2.npz',qpos=q,t=self.t,contact=self.contact.astype(np.uint8),source_frames=self.frames+1)
        save_50hz(q,self.t,self.contact)
        meta={'source_speed_threshold_m_s':.45,'source_height_band_m':.040,'source_height_baseline_m':self.baseline.tolist(),'contact_intervals':self.anchors,'collision_pairs':len(self.collision),'temporal_solver':{'success':bool(sol.success),'nfev':sol.nfev,'message':sol.message},'ankle_margin_solver':margin_results,'ankle_buffer_solver':buffer_results,'source_foot_height_m':self.human[:,:,2].tolist(),'source_foot_speed_m_s':self.source_speed.tolist()}
        meta['ankle_buffer_config']={'range_deg':[-14,14],'root_rotvec_bounds_rad':[.20,.20,.44],'root_rotation_weight':.5,'neighbor_weight':.20,'foot_orientation_weight':50}
        (OUT/'step1b_method.json').write_text(json.dumps(meta,indent=2)+'\n')
        print('saved v2 and 50 Hz',flush=True)

if __name__=='__main__':Retarget().solve()
