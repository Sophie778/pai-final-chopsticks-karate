"""Use capture's existing 0.60 s pause to reconcile measured robot pose with its hover pose."""
import numpy as np
import mujoco as mj
from controller import Capture, ACQUIRE, PAUSE, MOVE_SECONDS
from teacher import smooth

class BridgeCapture(Capture):
    def begin_bridge(self,goal,hand,quat,hover_quat):
        self.bridge_goal=np.asarray(goal).copy()
        self.bridge_hand=np.asarray(hand).copy()
        self.bridge_quat=np.asarray(quat).copy()
        inverse=self.bridge_quat.copy(); inverse[1:]*=-1
        error=np.empty(4); mj.mju_mulQuat(error,hover_quat,inverse)
        self.bridge_rotation=np.empty(3); mj.mju_quat2Vel(self.bridge_rotation,error,1.)

    def action(self,k,goal,hand_goal,tip):
        if not (ACQUIRE<=k<ACQUIRE+PAUSE):
            return super().action(k,goal,hand_goal,tip)
        self.steps=k
        self.goal,self.hand_goal=goal,hand_goal
        self.pick_xy=self.coarse_origin+self.coarse_delta
        hover,_,hand=self.motion(1.4)
        s=smooth((k+1-ACQUIRE)*self.dt,0.,MOVE_SECONDS)
        desired=self.bridge_goal+(hover-self.bridge_goal)*s
        fingers=self.bridge_hand+(hand-self.bridge_hand)*s
        delta=self.bridge_rotation*s
        dq=np.empty(4)
        mj.mju_axisAngle2Quat(dq,delta/max(np.linalg.norm(delta),1e-15),np.linalg.norm(delta))
        target=np.empty(4); mj.mju_mulQuat(target,dq,self.bridge_quat)
        # Current command quaternion is passed by the harness, never bean truth.
        inverse=self.command_quat.copy(); inverse[1:]*=-1
        err=np.empty(4); mj.mju_mulQuat(err,target,inverse)
        rot=np.empty(3); mj.mju_quat2Vel(rot,err,1.)
        command=desired.copy()
        if self.sent is not None: command+=.66*(goal-self.wanted)
        self.wanted=desired
        action=np.r_[command-goal,rot,fingers].astype(np.float32)
        self.sent=np.r_[goal+action[:3],action[6:]]
        return action
