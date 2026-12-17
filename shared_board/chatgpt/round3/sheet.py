"""R3OPTIC. A lossless image message for one 48 by 48 float32 plane.

The mixed-tile test and the frozen 3 by 3 response table are separate.
Every operation runs on CPU. No model, named object or pointer history
in the message. Dense grey values take a deliberately conservative path.
"""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from return_field import Trail,SIDE,SIZE,Branch,TOUCH,DONE,LIFT,SETTLE,spread

SIDE4=SIDE//4
COUNT=SIDE4**2
HEADER=COUNT//4
PLANE=SIZE//8
CODE="R3OPTIC"


def binary(a):
    if a.shape!=(SIDE,SIDE) or a.dtype!=np.float32 or not np.isfinite(a).all():
        raise ValueError("Expected one finite float32 drawing")
    return ((a==0)|(a==1)).all()


def encode(a,tiles=True):
    if not binary(a):
        return b"F"+a.astype("<f4",copy=False).tobytes()
    raw=a.astype(np.uint8)
    if tiles:
        pieces=raw.reshape(SIDE4,4,SIDE4,4).transpose(0,2,1,3).reshape(COUNT,16)
        n=pieces.sum(1,dtype=np.uint8)
        # Class 0 or 1 for a uniform tile. A value of 2 requests the
        # literal sixteen bits. No need to send the actual mean as well.
        uniform=(n==16).astype(np.uint8)
        ask=(n>0)&(n<16)
        if HEADER+2*int(ask.sum())<PLANE:
            uniform[ask]=2
            h=uniform.reshape(-1,4)
            tags=h[:,0]|(h[:,1]<<2)|(h[:,2]<<4)|(h[:,3]<<6)
            return b"T"+tags.tobytes()+np.packbits(pieces[ask]).tobytes()
    return b"B"+np.packbits(raw).tobytes()


def decode(buf):
    if not buf:
        raise ValueError("Missing format")
    if buf[0:1]==b"F":
        if len(buf)!=1+4*SIZE:
            raise ValueError("Bad grey plane")
        x=np.frombuffer(buf,dtype="<f4",offset=1).copy().reshape(SIDE,SIDE)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite samples")
        return x
    if buf[0:1]==b"B":
        if len(buf)!=1+PLANE:
            raise ValueError("Bad bit plane")
        return np.unpackbits(np.frombuffer(buf,np.uint8,offset=1)).reshape(SIDE,SIDE)
    if buf[0:1]!=b"T" or len(buf)<1+HEADER:
        raise ValueError("Bad format")
    z=np.frombuffer(buf,np.uint8,count=HEADER,offset=1)
    tag=((z[:,None]>>np.array([0,2,4,6],np.uint8))&3).reshape(-1)
    mixed=tag==2
    if (tag==3).any() or len(buf)!=1+HEADER+2*int(mixed.sum()):
        raise ValueError("Bad detail stream")
    rows=np.broadcast_to(tag[:,None],(COUNT,16)).copy()
    rows[mixed]=np.unpackbits(np.frombuffer(buf,np.uint8,offset=1+HEADER)).reshape(-1,16)
    return rows.reshape(SIDE4,SIDE4,4,4).transpose(0,2,1,3).reshape(SIDE,SIDE)


def patterns():
    return ((torch.arange(512)[:,None]>>torch.arange(9))&1).float()


def addresses(planes):
    # Row-major bits of the same zero-padded receptive field as unfold.
    src=np.pad(planes,((0,0),(1,1),(1,1))).astype(np.uint16)
    h=src[:,:,:-2]|(src[:,:,1:-1]<<1)|(src[:,:,2:]<<2)
    return h[:,:-2]|(h[:,1:-1]<<3)|(h[:,2:]<<6)


def cache(model):
    # A compiled part of the fitted optic. Rebuild on weight changes.
    return model.optic(patterns()).sigmoid().contiguous()


def activate(model,table,light,position):
    """Binary input required. The teacher, current pen and drawn picture are absent."""
    n=len(light)
    ids=addresses(light).astype(np.int64).reshape(-1)
    fields=table.index_select(0,torch.from_numpy(ids)).view(n,SIZE,2)
    ink,seed=fields.unbind(-1)
    running=torch.ones(n,dtype=torch.bool)
    return Trail(ink,seed,torch.zeros_like(ink),position.clone(),
                 torch.zeros_like(position),~running,running,position.clone())


def receive(model,table,packets,pen):
    a=np.stack([decode(b) for b in packets])
    if a.dtype==np.uint8:
        return activate(model,table,a,pen)
    return model.activate(torch.from_numpy(a).float(),pen)


def compact(model,table,x,pen,tiles=True):
    return receive(model,table,[encode(a,tiles) for a in x.numpy()],pen)


class SameHand(Branch):
    """R3FIELDR with one CPU shortcut, only spread where a return is required."""
    def step(self,st,mode="normal"):
        flat=mode=="flat"
        if flat:
            q=st.presence*(1-st.mark)
            cutoff=.5
        else:
            q=st.presence if mode=="erase" else self.charge(st.presence,st.mark)
            cutoff=self.release.sigmoid()
        new=q>cutoff
        ready=q*new
        if flat:
            pixel=self.grid.index_select(0,ready.argmax(1))
            d=(pixel-st.position).sign()
            motor=(d[:,None]==self.command[:9]).all(-1).long().argmax(1)
            up=torch.where(new.any(1),motor,DONE)
        else:
            up=self.approach(st,ready,mode=="pool")

        p=st.position[:,None]+self.offset
        safe=(p>=0).all(-1)&(p<SIDE).all(-1)
        xy=p.clamp(0,SIDE-1)
        addr=xy[:,:,1]*SIDE+xy[:,:,0]
        own=st.mark.gather(1,addr)*safe
        active=new.gather(1,addr)&safe
        if flat:
            strength=active.float()*2.
        else:
            learned=self.moving(q.gather(1,addr)*safe,own,st.last)
            strength=active*(2.+torch.sigmoid(.25*(learned[:,:8]-learned[:,8:])))
        distance={"local":0,"brief":4}.get(mode,SETTLE)
        # A settling operation is needed only at a possible dead end.
        # This shortcut changes no active direction and stores no queue.
        need=(~active.any(1))&st.pressure&st.running
        if distance and need.any():
            waves=spread(new[need].float(),st.mark[need],distance)
            inward=waves.gather(1,addr[need])*own[need]
            strength[need]=torch.maximum(strength[need],inward)
        if mode!="gap":
            near=(p==st.first[:,None]).all(-1)
            strength=torch.maximum(strength,.01*near.float())
        # Range of the rails at a terminal is 2..3 fresh, .92^24..1
        # back along a branch, .01 home within one step, .005 release.
        choice=torch.cat([strength,strength.new_full((len(p),1),.005)],1).argmax(-1)
        down=torch.where(choice.eq(8),LIFT,choice)
        action=torch.where(st.pressure,down,up)
        code=torch.where(st.running,action,DONE)
        first=torch.where(code.eq(TOUCH)[:,None],st.position,st.first)
        return code,Trail(*super().apply_action(st,code),first)
