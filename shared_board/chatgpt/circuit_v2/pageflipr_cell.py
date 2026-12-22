"""PAGEFLIPR. A learned positional current at readout, holding the deposit and movements fixed."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pageflipr_cases as tasks
from pageflip_cell import Navigator,indicator
from glanceback_cell import State,ACTIVE,SOURCE,read_page,serve
from inset_cell import KEY,ROWS,DIGITS,LINES,ascii_light,sheets


def features(reader,question):
    pulse=reader.signals(question)
    mean=pulse.sum(1)/question[:,:,-1:].sum(1).clamp_min(1.)
    return torch.cat((pulse[:,0],pulse.amax(1),mean,mean.new_ones(len(mean),1)),1).double()


def classify(reader,question,weights):
    # Last axis is preserve followed by the existing bank in its actual physical order.
    voltage=tasks.GAIN*(features(reader,question)@weights)
    return voltage.softmax(-1)


@torch.no_grad()
def fit(reader,pins,lessons):
    pieces=[]
    for k in range(0,len(lessons),32):
        x=sheets([pins.encode(ascii_light(s)) for s,_,_ in lessons[k:k+32]])
        pieces.append(features(reader,x.x))
    x=torch.cat(pieces)
    y=torch.tensor([[a,b] for _,a,b in lessons])
    goals=torch.eye(ROWS+1,dtype=x.dtype)[y].flatten(1)
    assert x.shape==(len(y),145)
    a=x.T@x+tasks.RIDGE*torch.eye(145,dtype=x.dtype)
    w=torch.linalg.solve(a,x.T@goals)
    assert torch.isfinite(w).all()
    proba=(tasks.GAIN*(x@w)).view(-1,2,ROWS+1).softmax(-1)
    value,choice=proba.max(-1)
    counts=(torch.where(value>=.5,choice,0)==y).sum(0)
    return w.view(145,2,ROWS+1).transpose(0,1).contiguous(),counts.tolist()


def steer(field,bank,prob):
    assert prob.shape==(len(bank),ROWS+1)
    peak,which=prob.max(-1)
    admitted=((peak>=.5)&which.ne(0)).unsqueeze(-1)
    letters=bank[:,:,KEY:].reshape(-1,ROWS,DIGITS,LINES)
    presence=letters[:,:,0,0].abs()
    # Retain part of the ordinary read. A missing row receives no invented letters.
    blend=prob[:,:1]*field.evidence+prob[:,1:]*presence
    shares=torch.where(admitted,blend.to(bank),field.evidence)
    voltage=torch.bmm(shares[:,None],letters.flatten(2)).view(-1,DIGITS,LINES)
    return field._replace(evidence=shares,level=shares.sum(1),value=voltage)


class Read:
    # Non-recurrent operation on the existing parameters, used only at visible inspection.
    def __init__(self,ordinary,weights):
        self.ordinary=ordinary
        self.update=ordinary.update
        self.combine=ordinary.combine
        self.currents=ordinary.currents
        self.contact=weights

    def attend(self,bank,cue):
        field=self.ordinary.attend(bank,cue)
        return steer(field,bank,classify(self.ordinary,cue,self.contact))


class Place(Navigator):
    def __init__(self,engine,contact,turn,weights):
        super().__init__(engine,contact,turn)
        self.position=Read(self.word,weights) if weights is not None else None

    def take(self,rgb,s):
        # Early return for every branch except the instant the page is actually read.
        if s.choice!=3 or self.position is None or not bool(s.light[ACTIVE]) or int(s.light[SOURCE])!=2:
            return super().take(rgb,s)
        assert len(s.light)==26
        view=indicator(self.w,rgb)
        if not view:
            return s._replace(closed=2)
        volts=s.light.clone()
        if not volts[24]:
            turn=bool(self.active_turn and volts[21+view]>0)
            volts[24],volts[25]=view,float(turn)
            s=s._replace(light=volts,levels=volts)
            if turn:
                return s
        elif int(volts[24])==view:
            return s
        seen=read_page(self.w,rgb)
        if seen is None:
            return s._replace(closed=2)
        m=s.page.language
        ordinary,cue,record,bank=m[-1]
        result=serve(self.net.writer,self.position,bank,(ordinary,m[:-1],cue),record,True,True,seen)
        dest=int(s.light[:3].argmax())
        assert dest==1
        return State(s.page._replace(language=result),s.light,dest,0,True,3,s.light)
