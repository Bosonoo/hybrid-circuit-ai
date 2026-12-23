"""PINIONR. Current added at the key's press and release. No scene or labels."""
import numpy as np
from pinion_cell import motion,withdraw,mix

ARMS=("prior","pressure","landing","both","sham","teacher")


def wire(v,raw,delta,down):
    e=np.concatenate((delta/6.,raw[:,:2]/6.,raw[:,2:],down[:,None]),axis=1).astype(np.float32)
    a=e @ v["gate"].T+v["offset"]
    g=1./(1.+np.exp(-np.clip(a[:,:16],-30.,30.)))
    return (g*np.tanh(a[:,16:])) @ v["read"].T+v["rest"]


def adjust(weights,arm,raw,delta,down):
    if arm=="prior":return raw
    opening=(raw[:,2]>=.65)&(down==0)
    mask=opening|(down>0)
    result=raw.copy()
    if mask.any():
        if arm=="teacher":
            result[mask,:2]=delta[mask]
            result[down>0,2]=0.
        else:
            z=wire(weights,raw[mask],delta[mask],down[mask])
            if arm!="pressure":result[mask,:2]+=6.*z[:,:2]
            if arm!="landing":
                result[mask,2]=np.clip(result[mask,2]+down[mask]*z[:,2],0.,1.)
        result[mask,:2]/=np.maximum(1.,np.linalg.norm(result[mask,:2],axis=1,keepdims=True)/6.)
    return result


def steer(params,kind,old,aim,pos,down,pair,weights,arm):
    a,b=motion(params,kind,old,aim,pos,down,pair)
    return adjust(weights,arm,a,(aim+pair[0])-pos,down),b
