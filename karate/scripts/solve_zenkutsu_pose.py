import sys;sys.path.insert(0,'scripts')
import numpy as np,mujoco,json
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from retarget_step1b import Retarget
ik=Retarget();m=ik.m;d=mujoco.MjData(m)
Q=np.load('reference/start_pose.npz')['qpos'];q0=Q[0]
def fk(q): d.qpos[:]=q;mujoco.mj_forward(m,d)
X=lambda n:d.body(n).xpos.copy()
M=lambda n:d.body(n).xmat.reshape(3,3)
fk(q0);rf=X('right_ankle_roll_link')
sole=lambda b:X(b)+M(b)@ik.sole
rs=sole('right_ankle_roll_link')
KF=float(sys.argv[6]) if len(sys.argv)>6 else .09
FK=np.radians(float(sys.argv[8])) if len(sys.argv)>8 else 1.
def solve(L=.45,W=.22,rear=35,hip=30,H=90,front=float(sys.argv[7]) if len(sys.argv)>7 else .62,z=None):
    h=np.radians(H);u=np.array([np.cos(h),np.sin(h),0]);l=np.array([-np.sin(h),np.cos(h),0])
    ls=rs+L*u+W*l;ls[2]=.001;r_=rs.copy();r_[2]=.001
    FL=R.from_euler('z',H,degrees=True).as_matrix();FR=R.from_euler('z',H-rear,degrees=True).as_matrix()
    TR=R.from_euler('z',H-hip,degrees=True).as_matrix();base=R.from_euler('z',H-hip,degrees=True)
    lo=np.r_[[-3,-3,.4],[-.5]*3,m.jnt_range[1:,0]+.03];hi=np.r_[[3,3,1.],[.5]*3,m.jnt_range[1:,1]-.03]
    J={m.joint(i).name:i-1+6 for i in range(1,m.njnt)}
    for s in('left','right'): lo[J[s+'_ankle_roll_joint']]=-.23;hi[J[s+'_ankle_roll_joint']]=.23
    def un(x): return np.r_[x[:3],(R.from_rotvec(x[3:6])*base).as_quat()[[3,0,1,2]],x[6:]]
    def res(x):
        q=un(x);fk(q);o=[]
        o+=list(100*(sole('left_ankle_roll_link')-ls))+list(100*(sole('right_ankle_roll_link')-r_))
        o+=list((30*(M('left_ankle_roll_link')-FL)).ravel())+list((30*(M('right_ankle_roll_link')-FR)).ravel())
        o+=list((12*(M('torso_link')-TR)).ravel())+list((12*(M('pelvis')-TR)).ravel());o+=list(5*x[[J['waist_roll_joint'],J['waist_pitch_joint']]])
        o+=[6*max(x[J['right_knee_joint']]-.12,0)];o+=[4*(x[J['left_knee_joint']]-FK),20*max(-M('left_ankle_roll_link')[2,2]+.995,0)]                      # rear leg straight
        c=d.subtree_com[1];mid=(1-front)*r_+front*ls;o+=list(12*(c-mid)[:2])  # weight split
        kn=X('left_knee_link');an=X('left_ankle_roll_link');o+=[12*((kn-an)@u-KF),25*((kn-an)@l)]  # knee over toes, straight ahead
        w=X('left_wrist_yaw_link');el=X('left_elbow_link');sh=X('left_shoulder_yaw_link')
        o+=list(12*(w-(kn+.05*u))[:2])+[4*(w[2]-kn[2]-.22)]
        up=el-sh;fo=w-el;o+=[2*max(1-up@fo/np.linalg.norm(up)/np.linalg.norm(fo)-.02,0)]
        P=X('pelvis');Tm=M('torso_link');rw=X('right_wrist_yaw_link');rel=Tm.T@(rw-P)
        o+=list(np.array([10,6,10])*(rel-np.array([-.03,-.15,.10])));re_=X('right_elbow_link');fa=Tm.T@(rw-re_);fa/=np.linalg.norm(fa);o+=list(2.5*(fa-np.array([1.,.05,0])));
        for sd in('left','right'):  # forearm roll only: knuckles as far up (left) / down (right) as a straight wrist allows
            Hm=M(sd+'_wrist_yaw_link');f=Hm[:,0];up_=np.array([0,0,1.])-f[2]*f;up_/=max(np.linalg.norm(up_),.2);o+=list(1.5*(Hm[:,1]-up_))
        re=X('right_elbow_link');o+=[4*max((Tm.T@(re-P))[0]+.2,0)]
        o+=list(.04*(x[6:]-q0[7:]));o+=list(8*x[[J[s+'_wrist_'+k+'_joint'] for s in('left','right') for k in('pitch','yaw')]])
        o+=[60*max(.008-mujoco.mj_geomDistance(m,d,int(a),int(b),.03,None),0) for a,b in pairs]
        return o
    best=None;pairs=[]
    for zz in(.60,):
        x0=np.r_[(rs+ls)[:2]/2,zz,0,0,0,q0[7:]]
        x0[J['left_knee_joint']]=1.1;x0[J['left_hip_pitch_joint']]=-.9;x0[J['right_knee_joint']]=.15
        s=least_squares(res,np.clip(x0,lo+1e-4,hi-1e-4),bounds=(lo,hi),max_nfev=60)
        for _ in range(2):
            fk(un(s.x));near=[p for p in ik.collision if mujoco.mj_geomDistance(m,d,int(p[0]),int(p[1]),.04,None)<.03]
            if all(mujoco.mj_geomDistance(m,d,int(a),int(b),.04,None)>.004 for a,b in near): break
            pairs=near;s=least_squares(res,s.x,bounds=(lo,hi),max_nfev=25)
        best=s
    q=un(best.x);fk(q)
    kn=lambda s:(lambda a,b:180-np.degrees(np.arccos(a@b/np.linalg.norm(a)/np.linalg.norm(b))))(X(s+'_hip_yaw_link')-X(s+'_knee_link'),X(s+'_ankle_roll_link')-X(s+'_knee_link'))
    c=d.subtree_com[1];info=dict(cost=round(best.cost,3),sole_err_mm=round(1000*max(np.linalg.norm(sole('left_ankle_roll_link')-ls),np.linalg.norm(sole('right_ankle_roll_link')-r_)),1),knee=[round(kn('left')),round(kn('right'))],pelvis_tilt=round(np.degrees(np.arccos(M('pelvis')[2,2])),1),waist_rpy=np.degrees(q[[7+m.joint('waist_%s_joint'%k).id-1 for k in('roll','pitch','yaw')]]).round().tolist(),tilt=round(np.degrees(np.arccos(M('torso_link')[2,2])),1),head=round((X('torso_link')+.4*M('torso_link')[:,2])[2],3),pelvis_z=round(q[2],3),front_weight=round(float((c-rs)@u/L),2),hikite_rel=np.round(M('torso_link').T@(X('right_wrist_yaw_link')-X('pelvis')),3).tolist(),elbow_rel=np.round(M('torso_link').T@(X('right_elbow_link')-X('pelvis')),3).tolist(),knee_fwd_lat=[round(float((X('left_knee_link')-X('left_ankle_roll_link'))@v),3) for v in(u,l)],wrist_minus_knee=np.round(X('left_wrist_yaw_link')-X('left_knee_link'),3).tolist(),clear_mm=round(1000*min(mujoco.mj_geomDistance(m,d,int(a),int(b),.05,None) for a,b in ik.collision),1),near_limit=[m.joint(i).name for i in range(1,m.njnt) if min(q[6+i]-m.jnt_range[i,0],m.jnt_range[i,1]-q[6+i])<.05])
    return q,info
L,W,rear,hip=map(float,sys.argv[1:5]);q,i=solve(L,W,rear,hip);print('wrist deg L/R roll pitch yaw',np.degrees(np.r_[q[26:29],q[33:36]]).round(),[round(float(M(s+'_wrist_yaw_link')[2,1]),2) for s in('left','right')],json.dumps(i));P=Q.copy();P[:]=q;np.savez('work/end_%s.npz'%sys.argv[5],qpos=P)
