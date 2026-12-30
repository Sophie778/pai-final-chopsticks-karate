"""Adapter between v5 and a controller with no access to simulated objects."""
import numpy as np
from control import Controller
from vision5 import COLORS,detect,rule
from home_env import instruction

def start(env,mode,color,row,selector=None):
    overview=env.render()['overview']
    dets=detect(overview)
    origin=env.midpoint()[:2]
    if mode=='oracle':
        # Known instruction colour. Resolve duplicates using only RGB and robot FK.
        j=rule(dets,COLORS.index(color),origin)
    else:
        from choose import lookup
        task=instruction(color) if mode=='instruction' else ''
        row['task']=task
        j=(selector or lookup)(overview,task,origin)
    c,xy,uv,_=dets[j]
    policy=Controller(xy,c,env.home.copy(),env.home_yaw,env.start.copy(),
                      env.offset.copy(),env.closed.copy(),env.stroke.copy())
    row.update(pick=xy.tolist(),uv=uv.tolist(),detected=COLORS[c],n=len(dets),index=j)

    def step(robot):
        if robot.steps in (70,75):
            cam=robot.data.camera('wrist')
            policy.refine(robot.render()['wrist'],cam.xpos.copy(),
                          cam.xmat.reshape(3,3).copy(),robot.model.cam_fovy[cam.id])
            row.update(refined=policy.pick_xy.tolist(),updates=len(policy.sightings))
        return policy.action(robot.steps,robot.goal.copy(),robot.hand_goal.copy(),
                             robot.midpoint())
    return step
