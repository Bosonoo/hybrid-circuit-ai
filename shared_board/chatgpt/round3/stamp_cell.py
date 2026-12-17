"""R3STAMP. A demonstrated convention controls the same photo-preference contacts."""
from pathlib import Path
import os
import sys
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from permit_cell import (Permit,LocalTrip,DEFAULT,TAGS,weights,Repeated,fitted,motor,
                         Player,identity,ARCHIVE,checksum,digest,CHARGE,HOLD,SOUND,OCC)
from port_cell import INK,VOICE,REST,Slow,encode
from canvas_runtime import ALPHABET,standard,prompt,SIDE
from focus_cell import build,ROWS,BANK
from weave_cell import Potentials

CODE="R3STAMP"
LESSON=CHARGE+1
WAIT,PREVIEW,COMMIT,WATCH=range(7,11)
SALTS=(260081,438997)


def screen(photos,views):
    """Two full camera planes and five aligned 8 by 8 crops, packed together."""
    assert views.shape==(len(photos),5,64)
    aux=F.pad(views.float().reshape(-1,5,8,8),(0,SIDE-8,0,SIDE-8))
    return torch.cat((photos,aux),1)


class Learning(Permit):
    def __init__(self,tag,*args):
        super().__init__(tag,*args)
        circuits,_=build(tag[0]+"D"+tag[1])
        self.fingerprint=checksum(circuits)
        # Use stateless current generators only. No second session or state.
        # In particular the optional prediction head has no action path here.
        del circuits.future
        self.plate.effects=circuits.to(self.dev)

    def initial(self,n):
        state=super().initial(n)
        return (*state,state[CHARGE].new_full((n,ROWS,BANK),.5))

    def admit(self,st,idx,raw,rgb):
        if rgb.shape[1]==2:
            return super().admit(st,idx,raw,rgb)
        # Same step with a visible tool. Only visual change can open a row.
        film=rgb[:,2:,:8,:8].reshape(len(idx),5,64)
        rgb=rgb[:,:2]
        ids=encode(raw).to(self.dev)
        data=st[INK].index_select(0,idx)
        nxt,eye=self.sight(data,ids,rgb,sharp=True)
        tool=self.plate.effects
        memory=(st[LESSON].index_select(0,idx)-.5)*2.
        q=tool.describe(ids[:,None,:9,:10],film[:,None])
        urge=tool.answer(q,memory).logits[:,0].argmax(-1)
        exposed=film[:,0].amax(-1).gt(.5)
        watching=q.write[:,0]&exposed
        row=tool.row(q)
        new=torch.cat((row,memory[:,:-1]),1)
        entered=torch.where(watching[:,None,None],new,memory)
        st[LESSON].index_copy_(0,idx,entered*.5+.5)

        # Store the actual spot proposal, regardless of what the original
        # utterance parser would have concluded. Resolve a physical referent
        # through the same eye, never from the scripted scene index.
        old=st[CHARGE].index_select(0,idx)
        nxt,result,choice=self.connect(st,idx,ids,rgb,data,nxt,eye)
        spot=rgb[:,0].amax((1,2)).gt(.5)
        editing=exposed&spot&choice&~watching
        local=watching|editing
        available=eye.shape.sum(1).gt(.5)
        a,photos,_,_,_=self.currents(ids,data)
        chosen=eye.shape[:,None] @ photos
        active=editing&available&urge.ne(0)
        keep=active&urge.eq(2)
        # The same bounded write rule as a spoken change. A preview can
        # drive the mouth immediately but supplies no permanent charge.
        pulse=Potentials(a.place,keep.float()[:,None],a.ask*0.,chosen)
        final,_=self.plate.stream((old-.5)*2.,pulse,photos)
        merge=lambda x,y:torch.where(local.view(-1,*([1]*(x.ndim-1))),x,y)
        stable=merge(.5+final*.5,st[CHARGE].index_select(0,idx))
        st[CHARGE].index_copy_(0,idx,stable)
        voice=(eye.shape[:,None] @ data[:,:,:SOUND]).squeeze(1)*active[:,None]
        command=torch.where(watching,WATCH,WAIT+urge*active.long())
        extra=F.one_hot(command,WATCH+1).float()
        mode=F.pad(result.mode,(0,WATCH+1-result.mode.size(1)))
        result=result._replace(mode=merge(extra,mode),sound=merge(voice,result.sound),
            point=merge(0.*result.point,result.point),field=merge(0.*result.field,result.field),
            paint=merge(0.*result.paint,result.paint),passive=merge(0.*result.passive,result.passive),
            unknown=merge((~active).float(),result.unknown),update=merge(0.*result.update,result.update))
        nxt=merge(data,nxt)
        choice=choice|local
        st[INK].index_copy_(0,idx,nxt)
        # An active frame or a previously charged visual group is the
        # physical supply for the visual request branch.
        lit=rgb.amax((1,2,3)).gt(0) | data[:,:,OCC].amax(1).gt(0)
        held=result.mode[:,HOLD].gt(.5)
        visual=held | choice | (lit & result.passive.lt(.5))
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


class Companion(LocalTrip):
    core=Learning
    series=CODE

    @torch.inference_mode()
    def __init__(self,tag=DEFAULT,batch=1,dev="cpu",source=None):
        if tag not in TAGS or not 1<=batch<=128:
            raise ValueError("Unknown circuit or session size.")
        self.tag,self.batch,self.layer,self.dev=tag,batch,self.series,dev
        if source is None:
            source=weights(int(tag[1]),Path(os.environ.get(
                "CIRCUIT_NETS",Path.home()/"Downloads/v1_run3_nets.tar")))
        sight=Repeated(tag[0]).to(dev)
        sight.load_state_dict(fitted(tag[0]+"I"+tag[1],dev).state_dict())
        sight.eval().requires_grad_(False)
        hand=motor(tag[0]+"PE"+tag[1],dev)
        self.model=self.core(tag,dev,batch,source,sight,hand)
        self.stream=Player(self.model,batch)
        self.parts=dict(**identity(self.model),field=checksum(self.model.line),
                        choice=self.model.provenance,policy=checksum(self.model.plate.policy),
                        editor=self.model.fingerprint)
        checks=[ARCHIVE,tag,str(batch),self.layer,*self.parts.values()]
        self.identity=digest(".".join(checks).encode())
        self.clear()
        self.size=sum(x.nbytes for x in self.all_numeric())

    @torch.inference_mode()
    def show(self, lines, cards=None):
        if len(lines) != self.batch:
            raise ValueError("Expected one message per user.")
        n = self.batch
        lines = [standard(q) for q in lines]
        if cards is not None:
            if (cards.dtype!=torch.float32 or tuple(cards.shape) not in ((n,2,SIDE,SIDE),(n,7,SIDE,SIDE)) or cards.device.type!=self.dev or
                    not torch.isfinite(cards).all() or cards.min()<0 or cards.max()>1):
                raise ValueError("Expected two camera planes with five optional tool views.")
        received, address, signals = self.model.observe(
            self.state, torch.arange(n, device=self.dev), lines, cards)
        pending = [prompt(q)[::-1] for q in received]
        code = torch.zeros(n, dtype=torch.long)
        caps = [False] * n
        answers = [""] * n
        running = set(range(n))
        # Preserve the exact state at each emitted newline. The other
        # lanes can be longer. Any dummy ticks in a completed lane are
        # isolated and reversed, including the in-place mutable links.
        suspended = []
        while running:
            closing = []
            for i in running:
                if pending[i]:
                    code[i] = pending[i].pop()
                elif code[i].item() == 0:
                    closing.append(i)
            choice = self.stream(code).cpu().tolist()
            running.difference_update(closing)
            if closing and running:
                ids = torch.tensor(closing, device=self.dev)
                suspended.append((ids, tuple(v.index_select(0, ids) for v in self.state)))
            for i in running:
                if pending[i]:
                    continue
                c = choice[i]
                if c == 0 or len(answers[i]) == 95:
                    caps[i] = c != 0
                    code[i] = 0
                else:
                    answers[i] += ALPHABET[c]
                    code[i] = c
        for ids, snap in suspended:
            for dest, saved in zip(self.state, snap, strict=True):
                dest.index_copy_(0, ids, saved)
        return answers, caps, received, address, signals
