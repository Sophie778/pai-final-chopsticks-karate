"""Pixel coordinates use integer pixel centres. Units in the controller are metres."""
import cv2
import numpy as np

cv2.setNumThreads(1)
Z=.50325
CAM=np.array([.004,-.190,.603])
C,S=np.cos(np.deg2rad(14)),np.sin(np.deg2rad(14))
AXES=np.array([[1,0,0],[0,S,-C],[0,C,S]])
F=112/np.tan(np.deg2rad(47/2))
COLORS=('red','green','white')

def unproject(uv, cam=CAM, axes=AXES, focal=F):
    u,v=uv-111.5
    ray=axes@np.array([u,-v,-focal])
    return cam[:2]+ray[:2]*((Z-cam[2])/ray[2])

def detect(rgb):
    r,g,b=rgb.astype(np.float32).transpose(2,0,1)
    masks=[(r>1.6*g)&(r>1.65*b)&(r>45),
           (g>1.55*r)&(g>1.45*b)&(g>40),
           (r>122)&(abs(r-g)<13)&(r-b<32)&(b-r<3)]
    result=[]
    for c,mask in enumerate(masks):
        n,lab,stat,cent=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for j in range(1,n):
            x,y,w,h,a=stat[j]
            if not (15<=a<=180 and w<=20 and h<=17):continue
            uv=cent[j]
            p=unproject(uv)+np.array([.00005,-.00010])
            if -.043<p[0]<-.003 and abs(p[1])<.044:
                result.append((c,p,uv,int(a)))
    return sorted(result,key=lambda item:item[2][0])

def rule(dets, color, origin):
    return min(range(len(dets)),key=lambda j:(dets[j][0]!=color,
                                               np.linalg.norm(dets[j][1]-origin)))
