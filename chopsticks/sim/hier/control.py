"""DART motion with RGB updates. All state here is local to the robot controller."""
import numpy as np
from home_env import ChopsticksEnv as Home, rotation
from teacher import smooth
from vision import locate
from vision5 import COLORS

class Controller(Home):
    # Only inherit motion functions, not the simulator's reset or data.
    @property
    def dt(self):
        return .02

    def __init__(self, xy, color, home, home_yaw, start, offset, closed, stroke):
        self.home,self.home_yaw,self.start=home,home_yaw,start
        self.offset,self.closed,self.stroke=offset,closed,stroke
        self.pick_xy=xy.copy()
        self.anchor=xy.copy()
        self.color=COLORS[color]
        self.yaw=83.
        self.correction=np.zeros(3)
        self.sightings=[]
        self.reset_prediction()

    def refine(self, rgb, position, axes, fovy):
        xy=locate(rgb,self.color,self.anchor,position,axes,fovy)
        if xy is not None and np.linalg.norm(xy-self.anchor)<.0015:
            self.sightings.append(xy)
            self.pick_xy=np.mean([self.anchor,*self.sightings],axis=0)

    def action(self, k, goal, hand_goal, tip):
        self.steps=k
        self.goal,self.hand_goal=goal,hand_goal
        t=(k+1)*self.dt
        err=self.disturbance()
        goal,rot,hand=self.motion(t)
        if 1.40001<t<=3.00001:
            goal=self.approach_rgb(t,goal,tip)
        elif t>3:
            goal+=self.correction*(1-smooth(t,3.23,4.08))
        wanted=goal.copy()
        if self.sent is not None:
            goal+=.66*(self.goal-self.wanted)
        self.wanted=wanted
        a=np.r_[goal-self.goal-err[:3],0.,0.,rot,hand-err[3:]].astype(np.float32)
        self.sent=np.r_[self.goal+a[:3],a[6:]]
        return a

    def approach_rgb(self,t,goal,tip):
        # dart_teacher.approach in the frame of the current RGB estimate.
        prev,_,_=self.targets(t-self.dt)
        g=self.opening+(self.squeeze-self.opening)*smooth(t-self.dt,2.2,2.9)
        u=np.clip(g/self.opening,0.,1.)
        rel=np.array([self.x+3*max(g-.04,0),self.y-1.08*max(g-.04,0),self.z])
        rel+=np.array([-6.3-5.4*u,1.8*u+.3,-.18*u+.1*(1-u)])
        expected=np.r_[self.pick_xy,.5]+rotation(np.deg2rad(self.yaw))@rel*.001
        expected[2]+=.035*(1-smooth(t-self.dt,1.4,2.1))
        bias=tip-expected-(self.goal-prev)
        bias=np.sign(bias)*np.maximum(abs(bias)-[.0008,.0008,.00023],0.)
        self.correction+=.25*(np.clip(-.6*bias,-.004,.004)-self.correction)
        return goal+self.correction
