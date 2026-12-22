"""DESKGLASS. A provisional reader and a gated return from a physically inspected page.

There is no task, expected name, document object or event generator in this module.
"""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import glanceback_cell as link
from joinliner_cell import Boundary
from pageflip_cell import indicator
from storyglass_cell import observe,gain
from inset_cell import ROWS,TOTAL,sheets

MODES=("own","prior","timing","lens","shuffled","forced","deny")


def utility(x,agreement,contact):
    signal=gain.signals(x.detach().numpy(),np.array([agreement]))
    assert signal.shape==(1,15)
    return float(gain.predict(signal,np.asarray(contact))[0])


def reading(actor,stage,seen,record,bank):
    # The transient reading is from the currently visible surface, just as in
    # the language experiment. Keep the parent's two-sided persistent store.
    author=actor.net.writer
    (scores,state),weights=observe(author,stage,torch.ones(1,dtype=torch.bool),
        lambda _:seen,actor.features,actor.projection,"joint")
    u=actor.word.update(bank,sheets([author.pins.encode(seen)]),1,bank.new_ones(1))
    assert torch.equal(u[:,:ROWS//2],bank[:,:ROWS//2])
    pulse=(u.flatten(1),*state[-1][1:])
    return state[:-1]+(pulse,(record,),(scores,))


class Desk(Boundary):
    def __init__(self,base,local,projection,forecast,mode):
        assert isinstance(base,Boundary) and mode in MODES
        self.__dict__.update(vars(base))
        # Only the stateless local projection is retained. No second reader
        # can generate a spelling or decide on a destination.
        self.features=SimpleNamespace(local=local)
        self.projection=projection
        self.imported=mode not in ("prior","lens")
        self.detail=mode not in ("prior","timing")
        self.contact=forecast["shuffled" if mode=="shuffled" else "choose"]
        self.mode=mode if mode in ("forced","deny") else "own"
        self.deny=mode=="deny"

    def take(self,rgb,s):
        if s.choice==3:
            if not self.detail or int(s.light[:3].argmax())!=0:
                return super().take(rgb,s)
            # Use the existing learned page-turn signal. Do not direct the
            # hand to the opening. Repeated frames carry no additional votes.
            view=indicator(self.w,rgb)
            if not view:
                return s._replace(closed=2)
            pulse=s.light.clone()
            assert len(pulse)==26
            if not pulse[24]:
                turn=bool(self.active_turn and pulse[21+view]>0.)
                pulse[24],pulse[25]=view,float(turn)
                s=s._replace(light=pulse,levels=pulse)
                if turn:
                    return s
            elif int(pulse[24])==view:
                return s
            page=link.read_page(self.w,rgb)
            if page is None:
                return s._replace(closed=2)
            m=s.page.language
            ordinary,cue,record,bank=m[-1]
            ready=reading(self,(ordinary,m[:-1],cue),page,record,bank)
            return link.State(s.page._replace(language=ready),s.light,0,0,True,3,s.light)
        assert s.choice<0
        if not self.imported or not s.page.language or not s.page.language[-1][0][1]:
            return super().take(rgb,s)
        raw=link.line(self.w,rgb,68)
        if raw is None or not len(raw):
            return super().take(rgb,s)
        ids=self.port.encode(raw)
        routed=(link.GAIN*(link.words(ids)@self.route_weights)).softmax(-1)
        # Same predicted writing route as the earlier policy. If the actor
        # interpreted the request incorrectly, it receives no assistance.
        if int(routed.argmax())!=0 or float(routed.max())<link.THRESHOLD:
            return super().take(rgb,s)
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
