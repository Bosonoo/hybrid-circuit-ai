"""R3CANVASR. A single inhibited message can only excite the resting context."""
import os
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from canvas_runtime import (Studio,DEFAULT,Player,identity,weights,TAGS,ARCHIVE,digest)
from canvas_cell import (Canvas,Slow,INK,VOICE,OCC,REST,encode,motor)
from stance_weights import fitted
from stance_lessons import HOLD

CODE="R3CANVASR"


class Careful(Canvas):
    def admit(self,st,idx,raw,rgb):
        data=st[INK].index_select(0,idx)
        nxt,result=self.sight(data,encode(raw).to(self.dev),rgb,sharp=True)
        st[INK].index_copy_(0,idx,nxt)
        # An active frame or a previously charged visual group is the
        # physical supply for the visual request branch.
        lit=rgb.amax((1,2,3)).gt(0) | data[:,:,OCC].amax(1).gt(0)
        held=result.mode[:,HOLD].gt(.5)
        visual=held | (lit & result.passive.lt(.5))
        st[VOICE].index_copy_(0,idx,visual)
        rows,others=torch.where(visual)[0],torch.where(~visual)[0]
        code=torch.full_like(idx,REST)
        lines=[self.neutral]*len(idx)
        if len(others):
            keep=others.tolist()
            phrases,answer=Slow.listen(self,st,idx[others],[raw[i] for i in keep])
            for j,q in zip(keep,phrases,strict=True):
                lines[j]=q
            code[others]=answer
        if len(rows):
            ids=idx[rows]
            st[9][ids]=REST
            st[6].view(-1,8,6144)[ids,REST]=.5
            sound=result.sound[rows]
            st[13][ids,REST]=sound.view(-1,14,54)
            st[14][ids]=sound.amax(1)>.5
            st[15][ids]=len(self.neutral)+7
            st[16][ids]=1.
            st[17][ids]=0.
            st[18][ids]=0.
        return lines,code,visual,result


class Inhibited(Studio):
    @torch.inference_mode()
    def __init__(self,tag=DEFAULT,batch=1,dev="cpu",kind="I",settle="normal",
                 source=None,series=CODE):
        if tag not in TAGS or kind not in ("I","P") or not 1<=batch<=128:
            raise ValueError("Unknown circuit or session size.")
        self.tag,self.batch,self.layer,self.dev=tag,batch,series+"-"+kind,dev
        if source is None:
            source=weights(int(tag[1]),Path(os.environ.get(
                "CIRCUIT_NETS",Path.home()/"Downloads/v1_run3_nets.tar")))
        sight=fitted(tag[0]+kind+tag[1],dev)
        hand=motor(tag[0]+"PE"+tag[1],dev)
        self.model=Careful(tag,dev,batch,source,sight,hand,settle)
        self.stream=Player(self.model,batch)
        self.parts=identity(self.model)
        checks=[ARCHIVE,tag,str(batch),self.layer,*self.parts.values()]
        self.identity=digest(".".join(checks).encode())
        self.clear()
        self.size=sum(x.nbytes for x in self.all_numeric())
