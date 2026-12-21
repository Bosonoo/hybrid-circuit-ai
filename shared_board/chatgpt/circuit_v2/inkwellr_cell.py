"""INKWELLR. One update on visible editor acceptance, no text in the new trace."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inkwell_cell import (Transition,Ink,words,GAIN,THRESHOLD,line,read_page,project,State,commit)
from marginalia_cell import FEATURES,fit,COST


def adjust(rows,pins):
    # A constant receipt of 1 keeps the unmodified writer. At receipt 0
    # predict only the residual value of checking the empty page.
    assert len(rows)==336 and len(pins)==8
    x=torch.tensor([[r[k] for k in FEATURES] for r in rows],dtype=torch.float64)
    gain=torch.tensor([r["blank"]-r["direct"] for r in rows],dtype=torch.float64)
    assert gain.abs().sum()==0.
    return fit(x,gain-project(x,pins))


def level(x,pins,slope,seen):
    assert float(seen) in (0.,1.)
    a=project(x,pins)
    b=a+project(x,slope)
    return (a,b) if float(seen) else (b,a)


def receipt(mark,writing,letters,accepted):
    return float(bool(letters)) if writing and accepted else float(mark)


class Feedback(Transition):
    def __call__(self,x,s):
        if int(x[0,0])==2:
            return super().__call__(x,s)
        assert len(s[-1])==1 and tuple(s[-1][0].shape)==(4,)
        scores,m=self.writer.net(x,s[:-1])
        return scores,m+(s[-1],)


class Mindful(Ink):
    def __init__(self,root,seed,kind,author,weights,pins,slope,deny=False):
        super().__init__(root,seed,kind,author,weights,pins,deny)
        self.net=Feedback(author)
        self.slope=slope

    def act(self,rgb,st):
        # The sealed menu has already been matched to the visible W or C label.
        # A green strip confirms delivery. Withdrawal has a different colour.
        v,future=super().act(rgb,st)
        if not st.language or st.opening:
            return v,future
        old=st.language[-1][0]
        accepted=future.opening and np.array_equal(rgb[8,8],[10,117,86])
        if not accepted and (old[3] or not len(future.memory.expected)):
            return v,future
        record=old.clone()
        record[3]=float(bool(record[3]) or len(future.memory.expected)>0)
        record[1]=receipt(old[1],old[2],record[3],accepted)
        return v,future._replace(language=future.language[:-1]+((record,),))

    def take(self,rgb,s):
        author=self.net.writer
        if s.choice==3:
            seen=read_page(self.w,rgb)
            if seen is None:
                return s._replace(closed=2)
            m=s.page.language
            ordinary,cue,fresh=m[-1]
            updated=commit(author,(ordinary,m[:-1],cue),seen,fresh)
            dest=int(s.light[:3].argmax())
            assert dest in (0,1)
            return State(s.page._replace(language=updated),s.light,dest,0,True,3,s.light)
        assert s.choice<0
        visible=line(self.w,rgb,68)
        if visible is None or not len(visible):
            return s._replace(closed=2)
        text=bytes((visible+32).astype(np.uint8)).decode("ascii")
        ids=self.port.encode(visible)
        assert ids==author.reader.tokens(text)
        levels=(GAIN*(words(ids) @ self.route_weights)).softmax(-1)
        choice=int(levels.argmax()) if float(levels.max())>=THRESHOLD else 2
        mark=float(s.page.language[-1][0][1]) if s.page.language else 0.
        fresh=torch.tensor([float(not bool(s.page.language)),mark,float(choice==0),0.])
        if bool(fresh[0]):
            _,body=author.reader.net(torch.tensor([[0]]))
        else:
            body=s.page.language[:-2]
        x,stage=author.proposed(body,[text])
        access,opposite=level(x,self.pins,self.slope,mark)
        # The remaining values only record alternate currents. Neither
        # the supervisor nor a device adapter uses them to choose a motion.
        light=torch.cat((levels,access,opposite,levels.new_tensor([mark,float(fresh[0])])))
        if choice!=2 and not self.deny and float(access[0])>0.:
            choice=3
            ordinary,body,cue=stage
            updated=body+((ordinary,cue,fresh),)
        elif choice==2:
            # Preserve the hearing state but make no output or paper deposit.
            updated=author.start(stage[1])+((fresh,),)
        else:
            updated=commit(author,stage,None,fresh)
        return State(s.page._replace(language=updated),light,choice,int(choice==2),
                     False,choice,light)
