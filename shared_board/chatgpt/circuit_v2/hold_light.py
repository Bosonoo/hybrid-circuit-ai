"""Visible mode and tile contact projection for HOLDPAGE."""
import numpy as np
from envelope_eye import response,gather


def view(rgb):
    # Equal strips at every visit. No simulator flags.
    patch=rgb[74:178,40:488,1].astype(np.float32)
    return ((243.-patch.reshape(13,8,56,8).mean((1,3)))/196.).reshape(-1)


def question(p,rgb):
    strip=rgb[100:140,40:616,1].astype(np.float32)
    return gather(response(p,(243.-strip[None])/196.).argmax(1)[0])


def tiles(p,rgb):
    # Detect lit horizontal stretches at the tile band in screen coordinates.
    white=np.flatnonzero(rgb[240,:,1]==255)
    a,b,c=np.split(white,np.flatnonzero(np.diff(white)>1)+1) if np.sum(np.diff(white)>1)==2 else ([],[],[])
    if min(len(a),len(b),len(c))<160:
        return None,None
    centers=np.array([[x.mean(),264.] for x in (a,b,c)],np.float32)
    if np.any(centers[:,0]<80) or np.any(centers[:,0]>720):
        return None,None
    light=np.stack([rgb[244:284,int(x)-80:int(x)+80,1] for x in centers[:,0]]).astype(np.float32)
    codes=response(p,(255.-light)/208.).argmax(1)
    names=np.stack([gather(c)[0,:3] for c in codes])
    return names,centers
