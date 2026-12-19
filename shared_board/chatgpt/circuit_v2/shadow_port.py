"""An offline camera and marker only. No acquisition, windows or OS events."""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
import contract as io
import release

HEIGHT,WIDTH=720,1280
BRIDGE="f777c53d0d12b2e7543b10dadcf0415d714654a426a957554674b90edc8d6ac9"


@dataclass(frozen=True)
class Recording:
    image:torch.Tensor       # a single packed or row-padded HWC byte array
    channels:str
    origin:tuple             # physical pixels, can be negative
    body:io.Body             # physical cursor in the same global coordinates
    time_ns:int              # time at which observation is requested
    captured_ns:int          # distinct recorded exposure, unchanged on repeat


def observe(packet,previous):
    """Normalise observed samples only. No task, label, answer or viewport."""
    x=packet.image
    if (x.device.type!="cpu" or x.dtype!=torch.uint8 or x.shape!=(HEIGHT,WIDTH,4) or
        x.stride(0)<WIDTH*4 or x.stride()[1:]!=(4,1)):
        raise ValueError("expected a top-down four-channel byte raster")
    if packet.channels not in ("BGRA","RGBA"):
        raise ValueError("unknown channel order")
    if (not isinstance(packet.origin,tuple) or len(packet.origin)!=2 or
        not all(type(z) is int for z in packet.origin)):
        raise ValueError("expected physical pixel origin")
    body=packet.body
    if body.cursor.shape!=(1,2) or not torch.isfinite(body.cursor).all():
        raise ValueError("invalid cursor")
    pos=body.cursor-body.cursor.new_tensor([packet.origin])
    if (pos<0).any() or pos[0,0]>=WIDTH or pos[0,1]>=HEIGHT:
        raise ValueError("recorded cursor outside observation")
    a,b=packet.time_ns,packet.captured_ns
    if type(a) is not int or type(b) is not int or b<0 or a<b:
        raise ValueError("invalid recording timestamps")
    if previous is not None and (previous[0]>=a or previous[1]>b):
        raise ValueError("out-of-order observation")
    frame=x[:,:,:3]
    if packet.channels=="BGRA":
        frame=frame.flip(2)
    light=frame.permute(2,0,1).unsqueeze(0).contiguous().float()*(1./255.)
    dt=pos.new_tensor([.02 if previous is None else (a-previous[0])/1.e9])
    age=pos.new_tensor([(a-b)/1.e9])
    fresh=torch.tensor([previous is None or b!=previous[1]])
    if not torch.isfinite(age+dt).all():
        raise ValueError("nonfinite time")
    return io.Observation(light,pos,body.displacement.clone(),body.buttons.clone(),body.keys.clone(),
                           dt,age,fresh),(a,b)


def marker_method():
    # Import the verified legacy module without calling its entry point,
    # capture class, overlay constructor or learned pointer.
    file=release.BENCH/"screen_bridge.py"
    raw=file.read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(raw).hexdigest()!=BRIDGE:
        raise ValueError("screen bridge changed")
    paths=sys.path[:]
    try:
        sys.path.insert(0,str(release.BENCH))
        import screen_bridge
        if file.resolve()!=Path(screen_bridge.__file__).resolve():
            raise ValueError("wrong bridge")
        return screen_bridge.MarkerOverlay.update_marker
    finally:
        sys.path[:]=paths


class Drawing:
    """Data-only sink for the same marker coordinates as the existing bridge."""
    def __init__(self,scale):
        self.values={}
        self.colours={}
        self.scale=scale
        self.trail_pts=[]
        self.trail_id="line"
        self.cross_h="h"
        self.cross_v="v"
        self.dot="dot"
        self.canvas=self
        self.hud=SimpleNamespace(config=lambda **kw:None)
        self.root=SimpleNamespace(update_idletasks=lambda:None,update=lambda:None)

    def coords(self,tag,*values):
        self.values[tag]=tuple(values)

    def itemconfig(self,tag,fill):
        self.colours[tag]=fill

    def show(self,draw,pos,cmd):
        xy=pos[0]+cmd.velocity[0]
        moving=bool(cmd.move[0])
        draw(self,xy.tolist(),moving,"offline")
        a,b,c,d=self.values[self.dot]
        seen=((a+c)/2/self.scale,(b+d)/2/self.scale)
        if not all(map(math.isfinite,seen)):
            raise ArithmeticError("invalid marker")
        trail=self.trail_pts[-1]
        assert self.colours[self.dot]==("#22c55e" if moving else "#f43f5e")
        assert trail==(float(xy[0])*self.scale,float(xy[1])*self.scale)
        return max(abs(u-v) for u,v in zip(seen,xy.tolist(),strict=True))
