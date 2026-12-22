"""DESKGLASSR. Current-owner overlap with a learned estimate of how common the word is."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import deskglass_cell as parent
from deskglass_cell import link,ROWS,TOTAL,Boundary,utility

WIDTH=link.protect.rc.WIDTH
CUTOFF=2./WIDTH
MODES=("own","prior","rotate","off","forced","deny")


def learn(lines):
    # Sufficient statistic of individual practice words. No word table at test.
    rails=link.protect.rc.alphabet()
    accum=np.zeros((WIDTH,WIDTH))
    size=0
    for text in lines:
        x,n=link.protect.advance(rails,link.protect.blank(),text)
        assert n<=len(x)
        accum+=x.T @ x
        size+=n
    assert width_ok(accum,size) and size>0
    return accum/size,size


def width_ok(x,n):
    return x.shape==(WIDTH,WIDTH) and np.array_equal(np.diag(x),np.full(WIDTH,n))


def correction(current,preview,style):
    assert style in MODES and preview.shape==(WIDTH,)
    z=np.roll(preview,link.protect.rc.TURN) if style=="rotate" else preview
    frequency=float(z @ current @ z)/(WIDTH**2)
    return frequency,style=="off" or (style!="prior" and frequency>CUTOFF)


class Desk(parent.Desk):
    def __init__(self,base,local,projection,forecast,style,current):
        assert style in MODES and width_ok(current,1)
        super().__init__(base,local,projection,forecast,style if style in ("deny","forced") else "own")
        self.novelty=style
        self.moment=current

    def take(self,rgb,s):
        if s.choice==3:
            return super().take(rgb,s)
        assert s.choice<0
        if not self.imported or not s.page.language or not s.page.language[-1][0][1]:
            return Boundary.take(self,rgb,s)
        raw=link.line(self.w,rgb,68)
        if raw is None or not len(raw):
            return Boundary.take(self,rgb,s)
        ids=self.port.encode(raw)
        routed=(link.GAIN*(link.words(ids)@self.route_weights)).softmax(-1)
        # Same predicted writing route as the earlier policy. If the actor
        # interpreted the request incorrectly, it receives no assistance.
        if int(routed.argmax())!=0 or float(routed.max())<link.THRESHOLD:
            return Boundary.take(self,rgb,s)
        author=self.net.writer
        text=bytes((raw+32).astype(np.uint8)).decode("ascii")
        assert ids==author.reader.tokens(text)
        m=s.page.language
        record,n=link.deposit(m[-1][0],self.net.ions,text)
        record[0],record[2],record[3]=0.,1.,0.
        record[link.CHARGE]=max(float(record[link.CHARGE]),self.stale.drive(ids))
        bank=m[-2][0].reshape(1,ROWS,TOTAL)
        x,stage=author.proposed(m[:-2],[text])
        word,steps=link.preview(author,stage)
        sig=link.comparison.signature(self.net.ions,[word])
        match=float(link.comparison.alignment(record[link.BANK][None,:-1].numpy(),sig)[0])
        drive=utility(x,match,self.contact)
        mark=float(record[1])
        old,_=link.level(x,self.pins,self.slope,mark)
        prior=bool(link.update.permission([drive],[float(record[link.CHARGE])])[0])
        permit,near,other=link.inhibit(record,sig[0],prior,n)
        density,ignore=correction(self.moment,sig[0],self.novelty)
        if ignore and prior:
            permit=True
        sham=prior and other<link.protect.THRESHOLD
        role=(link.GAIN*(link.words(ids)@self.mission)).softmax(-1)
        stale=float(record[link.CHARGE])>0.
        light=torch.cat((routed,routed.new_tensor([drive,float(old[0]),mark,0.,
                match,float(record[link.CHARGE]),float(steps),float(permit),float(prior),
                near,other,float(sham)]),role,
                routed.new_tensor([float(link.accept(role)),float(stale),float(permit),0.])))
        ask=not self.deny and (self.mode=="forced" or permit)
        if ask:
            y,body,cue=stage
            ready=body+((y,cue,record,bank),)
            turn=(link.words(ids)@self.signal).tanh()
            light=torch.cat((light,turn.to(light),light.new_zeros(2)))
        else:
            ready=link.serve(author,self.word,bank,stage,record,False,False)
        choice=3 if ask else 0
        assert len(light)==(26 if ask else 22)
        return link.State(s.page._replace(language=ready),light,choice,0,False,choice,light)
