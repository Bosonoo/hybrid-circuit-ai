"""R3STILLR. Compare whole-window extrema and local opposing edge samples.

The lattice is hand-built. The nine-input contact learns which signs,
strengths and co-occurrences warrant motion. No connected components,
object coordinates, extra recurrent state or clock from the examiner.
"""
from pathlib import Path
from typing import NamedTuple
import sys
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from still_cell import Watch,Candidates,grids,TAGS,SIZES,OUT,HOME,MINIMUM,checksum,fingerprint

CODE="R3STILLR"
ARMS=("previous","practice","edges","retry")
LEARN=("practice","edges")


class Field(NamedTuple):
    reference:torch.Tensor
    surface:torch.Tensor
    motion:torch.Tensor
    confidence:torch.Tensor
    aim:torch.Tensor
    filled:torch.Tensor
    recent:torch.Tensor


def lattice(size):
    # All supported 6-square receptive fields in a native patch.
    # A hypothesis at (x,y) has geometric centre (x+1.5,y+1.5).
    p=grids(size-5)+1
    taps=torch.tensor([[-1,1],[-1,2],[4,1],[4,2],[1,-1],[2,-1],[1,4],[2,4]])
    outside=p[:,None]+taps
    inside=p[:,None]+taps.clamp(0,3)
    anchor=p+1
    sites=torch.cat((outside,inside,anchor[:,None]),1)
    index=sites[...,1]*size+sites[...,0]
    assert index.min()>=0 and index.max()<size*size
    return index,p.float()+1.5-size//2


class Surface(Watch):
    def __init__(self,family):
        super().__init__(family)
        for scale in sorted(set(SIZES)):
            index,xy=lattice(scale)
            self.register_buffer("tap"+str(scale),index)
            self.register_buffer("shift"+str(scale),xy)

    def initial(self,b):
        return Field(*super().initial(b),torch.zeros(b,1024))

    def local(self,frame,pos,centres,exists,scale):
        # Gather each focus once. No further image access.
        p=centres[:,:,None]+getattr(self,"at"+str(scale))
        x,y=p.unbind(-1)
        hand=pos.round().long()[:,None,None]
        ok=(x>=0)&(x<128)&(y>=0)&(y<128)&((p-hand).abs().amax(-1)>1)&exists[:,:,None]
        addr=(128*y+x).clamp(0,16383)
        patch=frame.flatten(1).gather(1,addr.flatten(1)).view_as(x)
        taps=getattr(self,"tap"+str(scale))
        xy=getattr(self,"shift"+str(scale))
        # Reserve -2 for truly unavailable samples. Zero is a real shade.
        samples=patch.masked_fill(~ok,-2.).index_select(2,taps.flatten()).view(
                   len(frame),centres.shape[1],len(xy),17)
        # Responses saturate gradually rather than applying an absolute
        # intensity floor to a small but real luminance change.
        d=samples[...,8:16]-samples[...,:8]
        valid=(samples.amin(-1)>=0.)&(d.abs().amax(-1)>0.)
        d=d/(.045+d.abs())
        value=torch.cat((d,2.*samples[...,16:17]-1.),-1)
        location=centres[:,:,None]+xy
        return value.flatten(1,2),location.flatten(1,2),valid.flatten(1)

    def focus(self,frame,pos,centres,exists,ambient):
        info=[self.local(frame,pos,centres[:,sl],exists[:,sl],scale)
              for sl,scale in ((slice(0,1),24),(slice(1,2),16),(slice(2,5),8))]
        return Candidates(*(torch.cat(v,1) for v in zip(*info,strict=True)),centres)

    def attend(self,frame,pos,st,retry,sharp=True):
        obs,priority=self.periphery(frame,st,"both")
        if retry:
            pad=F.pad(obs.surface[:,None],(1,1,1,1),mode="reflect")[:,0]
            neighbours=.25*(pad[:,:-2,1:-1]+pad[:,2:,1:-1]+pad[:,1:-1,:-2]+pad[:,1:-1,2:])
            residual=(obs.surface-neighbours).abs()
            priority=priority+.25*residual
            priority=priority.masked_fill(st.recent.reshape(-1,32,32)>.1,0.)
        centres,valid=self.proposals(pos,priority)
        if not sharp:
            valid=torch.zeros_like(valid)
        if retry:
            x,y=centres[:,1:].unbind(-1)
            # The centre of each acquired view is temporarily inhibited.
            # Unavailable views do not suppress future inspection.
            index=(y//4)*32+x//4
            recent=(.92*st.recent).scatter_reduce(1,index,valid[:,1:].float(),reduce="amax")
            obs=obs._replace(recent=recent)
        options=self.focus(frame,pos,centres,valid,None)
        return obs,options,centres.masked_fill(~valid[:,:,None],-1024)

    def forward(self,frame,pos,st,arm="retry",sharp=True):
        assert arm in ("edges","retry")
        obs,options,centres=self.attend(frame,pos,st,arm=="retry",sharp)
        # Compute the shared response only for nonconstant, legal sites.
        signals=torch.zeros_like(options.exists,dtype=torch.float32)
        mask=options.exists
        if mask.any():
            signals[mask]=self.sensor(options.x[mask]).squeeze(-1).sigmoid()
        rating,index=signals.max(-1)
        point=options.position[torch.arange(len(pos)),index]
        seen=rating>=MINIMUM
        aim=torch.where(seen[:,None],point,st.aim)
        strength=torch.where(seen,rating,.98*st.confidence)
        delta=aim-pos
        length=delta.norm(dim=-1)
        move=(strength>=.4)&(length>.45)
        vector=delta*torch.minimum(6./length.clamp_min(.01),torch.full_like(length,.35))[:,None]
        return obs._replace(confidence=strength,aim=aim),move,vector*move[:,None],seen,centres
