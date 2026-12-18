"""Private synthetic owner screens and consent. No live interaction."""
from collections import namedtuple
import numpy as np
import torch

from alias_memory import archive,signals
import alias_school as data
from colour_life import optical
import contract as io
import mini_windows as ui
import paper_window as w
from word_eval import stack_pages
import word_world

Swatch=namedtuple("Swatch",w.Screen._fields+("sample",))


class OwnerPad(w.Pad):
    def observe(self,screen,s):
        obs,frame,allowed=super().observe(screen,s)
        # Paint a sample on the displayed page. It is present on approvals
        # and shams. The same sample survives the two-tick duplicated frame.
        live=s.t>=screen.reveal
        tile=screen.sample[:,:,None,None].expand(-1,-1,14,20).clone()
        tile[:,:,:2]=240./255.
        tile[:,:,-2:]=16./255.
        rgb=obs.pixels.clone()
        view=rgb[:,:,2:16,104:124]
        x,y=s.body.cursor.round().unbind(1)
        under=((self.axis[104:124]-x[:,None]).abs()<=1)[:,None,:]
        under=under&(((self.axis[2:16]-y[:,None]).abs()<=1)[:,:,None])
        show=live[:,None,None,None]&~under[:,None]
        view.copy_(torch.where(show,tile,view))
        return obs._replace(pixels=rgb),frame,allowed


def history(origin,n):
    group="check" if origin==data.CHECK else "dev" if origin in data.DEV else "fresh"
    rng=np.random.default_rng(origin+11)
    names=data.invented(origin,n,group)
    layout=rng.permutation(n)
    old=rng.permutation(n)%10
    # Only the association differs within an affirmative pair. The later
    # four displayed wells and favourite-colour message are identical.
    which=np.stack([rng.permutation(10)[:4] for _ in range(n)])
    a,b,c,d=which.T
    original=np.concatenate((a,b,a,a))
    corrected=np.concatenate((c,d,d,b))
    # The verbal preference is always different, and unrelated to the name.
    fav=np.array([rng.choice([j for j in range(10) if j not in q]) for q in which])
    old=(fav+1+old%9)%10
    _,labels=ui.text(origin,n)
    def stage(day):
        mix=np.stack([rng.permutation(row) for row in which])
        idx=(layout+day)%4
        ask=[data.request(data.TRANSFER[i],p,name)
             for i,p,name in zip(idx,labels[:n],names,strict=True)]
        neg=[data.request(data.BLOCK[i%2],p,name)
             for i,p,name in zip(idx,labels[:n],names,strict=True)]
        return dict(mix=mix,requests=ask+ask+neg+ask)
    return dict(names=names*4,old=np.tile(old,4),fav=np.tile(fav,4),labels=labels,
                original=original,corrected=corrected,stage2=stage(2),stage3=stage(3))


def prompts(h,n,d,origin,sham=False):
    rng=np.random.default_rng(origin+37*d)
    # The last member of each group sees no affirmative exposure.
    approved=0 if sham else 3*n
    forms=data.SHOW if d==1 else data.REWORD
    return [rng.choice(forms if i<approved else data.NEG).format(word)
            for i,word in enumerate(h["names"])]


class Demonstration:
    def __init__(self,net,device):
        self.net=net
        self.pad=OwnerPad(device)
        self.device=device
        self.loop=None

    @torch.no_grad()
    def present(self,lines,colours,seed,state,foreign=False):
        frame=stack_pages(self.pad,lines,seed)
        if foreign:
            surface=frame.frame.clone()
            surface[:,:8,:8]=frame.background[:,None,None]
            frame=frame._replace(frame=surface)
        rgb=torch.as_tensor(ui.colour.SWATCH[colours],device=self.device).float()/255.
        shown=Swatch(*frame,rgb)
        initial=w.initial(self.net,shown,state)
        if self.loop is None:
            self.loop=w.Loop(self.net,self.pad,shown)
        end,tape=self.loop.run(shown,initial,word_world.FRAMES)
        # Neither the scorer nor the answer is shared with the policy.
        reads=optical(self.pad,tape,lines)
        before=archive(initial.live)
        after=archive(end.live)
        update=(before!=after).flatten(1).any(1)
        colour=signals(end.live)
        return end,dict(read=[z["read"] for z in reads],event=[z["event"] for z in reads],
                  changed=update.tolist(),charge=colour[:,:3].cpu().tolist(),
                  difference=float((before-after).abs().max()),
                  links=float((initial.live.charges.links-end.live.charges.links).abs().max()))

    def teach(self,h,n,day,origin,state=None,sham=False,foreign=False):
        lines=prompts(h,n,day,origin,sham)
        colours=h["original"] if day==1 else h["corrected"]
        return self.present(lines,colours,origin+1007*day,state,foreign)
