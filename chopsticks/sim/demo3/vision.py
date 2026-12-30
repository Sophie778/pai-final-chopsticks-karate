"""Estimate centre in the table plane from a calibrated 224px RGB image."""
import cv2
import numpy as np

cv2.setNumThreads(1)
HEIGHT = .50325

def locate(rgb, color, aim, camera_position, camera_axes, fovy):
    """Find a bean of the specified colour within 9 mm of the intended pinch.

    Uses only camera calibration, RGB and a nominal target point. The bean
    is still resting on its flat side when we take the picture.
    """
    h,w=rgb.shape[:2]
    r,g,b=rgb.astype(float).transpose(2,0,1)
    if color=='red':
        mask=(r>2.2*g)&(r>2*b)&(r>40)
    elif color=='green':
        mask=(g>2*r)&(g>2*b)&(g>40)
    else:
        mask=(r>70)&(np.abs(r-g)<.06*r)&(b<.99*r)&(b>.87*r)
    n,labels,stats,centroids=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    focal=.5*h/np.tan(np.deg2rad(fovy)*.5)
    result=None
    best=.009
    for j in range(1,n):
        if not 10<=stats[j,cv2.CC_STAT_AREA]<=250:continue
        u,v=centroids[j]+.5
        ray=camera_axes@np.array([u-w*.5,h*.5-v,-focal])
        xy=camera_position[:2]+ray[:2]*(HEIGHT-camera_position[2])/ray[2]
        dist=np.linalg.norm(xy-aim)
        if dist<best:
            result=xy
            best=dist
    return result

def observe(env, aim):
    cid=env.model.camera('wrist').id
    frame=env.render()['wrist']
    cam=env.data.cam_xpos[cid].copy()
    axes=env.data.cam_xmat[cid].reshape(3,3).copy()
    return locate(frame,env.color,aim,cam,axes,env.model.cam_fovy[cid]),frame

def test():
    from teacher import create, ROOT, mj
    from PIL import Image
    out=ROOT/'work/demo3'
    sheet=Image.new('RGB',(5*224,4*224))
    for i in range(20):
        e=create(i)
        with np.load(out/f'traces/{i:02}-teacher.npz') as f:
            q=f['qpos']
        errors=[]
        for k in [60,65,70,75,80]:
            e.data.qpos[:]=q[k]
            mj.mj_forward(e.model,e.data)
            aim=np.mean([e.data.site(n).xpos[:2] for n in ('tipA','tipB')],axis=0)
            estimate,im=observe(e,aim)
            if k==70:sheet.paste(Image.fromarray(im),(i%5*224,i//5*224))
            errors.append(None if estimate is None else np.round((estimate-e.initial_xy)*1e3,2).tolist())
        print(i,e.color,errors,flush=True)
        e.close()
    sheet.save(out/'wrist.jpg',quality=93)
if __name__=='__main__':test()
