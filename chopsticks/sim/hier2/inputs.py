"""Robot and image features only."""
import numpy as np
from vision5 import CAM,AXES,F

def plate(rgb):
    # Blue plate marker on the right. Inverse project to the table,
    # correcting perspective by the area of each pixel in world coordinates.
    r,g,b=rgb[130:,110:].astype(float).transpose(2,0,1)
    mask=(b>130)&(g-r>6)&(b-g>15)&(r>90)
    y,x=np.where(mask)
    rays=np.stack([x+110-111.5,111.5-y-130,np.full(len(x),-F)],1)@AXES.T
    z=(.5002-CAM[2])/rays[:,2]
    xy=CAM[:2]+rays[:,:2]*z[:,None]
    if not len(xy):
        raise ValueError('plate not detected')
    return np.average(xy,axis=0,weights=z**3)

def geometry(xy,origin,dish):
    xy=np.asarray(xy)
    d=xy-dish
    t=xy-origin
    return np.column_stack([xy,d,t,np.linalg.norm(d,axis=1),
                            np.linalg.norm(t,axis=1)])/0.03
