"""One question can excite extra voice currents but cannot grant a change.

As in local_order, listening and speaking share the same recurrent cells.
There is no private replay loop, alternate generator or outgoing text path.
"""
import torch
from torch import nn
from core import VOCAB
from compare_voice import Comparison,contrast
from fourth_line import Open
from local_order import restrict
from page import current
from recital import FIELDS,Talk,TRACE,transmit
from say import send
from series_order import residual


ROWS=4
GAP=.02


def discuss_only(detail,question,yes,no,report):
    return question|detail,yes&~detail,no&~detail,report&~detail


def detects(line,rows):
    return (line.norm(dim=1,keepdim=True)>.1)&(residual(line,rows)<GAP)


class Compare(Open):
    def __init__(self,seed):
        super().__init__(seed)
        self.voice=Comparison()
        self.descriptions=nn.Parameter(torch.zeros(ROWS,TRACE),requires_grad=False)

    def descriptive(self,state):
        return detects(state,self.descriptions)

    def discuss(self,st,encoded,read,begin,feedback,back,page):
        wait=st.pause
        r=wait.talk
        in_question=wait.pending>.5
        closing=wait.report>.5
        local=page&(in_question|closing)
        # Clear only the live utterance on page disappearance. The offered
        # spectrum and the decision persist independently of the scanner.
        r=Talk(*(z if k in ("offer","consent") else z*local for k,z in zip(FIELDS,r,strict=True)))
        drive,end,r2=send(self,r,encoded[:,:VOCAB],read&local)
        voltage=self.sentence(drive,r.line)
        r=r2._replace(line=transmit(r.line,voltage,end))
        # The physical feedback population is available while listening.
        # On a response onset the generator below starts with zero charge.
        stored=self.joined(drive,r.voice)
        r=r._replace(voice=transmit(r.voice,stored,end))
        groups=self.sentence.selection(r.line)
        question,yes,no,report=restrict(groups,r.voice).split(1,1)
        detail=self.descriptive(r.line)
        question,yes,no,report=discuss_only(detail,question,yes,no,report)
        # Both noun traces must match. A new question cancels prior assent.
        same=(r.noun*st.arm.features[:,4:]).sum(1,keepdim=True)>.8
        opened=begin&in_question&local
        asking=opened&question&same&(r.pigment[:,:1]>.5)
        telling=begin&closing&local&report&(wait.used[:,:1]>.5)
        choice=(yes.float()-no.float())*(r.offer[:,:1]>.5)
        offer=transmit(r.offer,r.pigment,asking)
        decision=transmit(r.consent,choice,opened)
        mode=transmit(r.mode,torch.cat((asking,telling),1).float(),begin)
        rgb=torch.where(in_question,offer[:,1:],wait.used[:,1:])
        speaking=mode.sum(1,keepdim=True)>.5
        # Onsets initialise the speaking population. Current flows again
        # only after a measured key-down edge from the returned body.
        signal=contrast(rgb,st.arm.second[:,1:],
                        (in_question&detail&(mode[:,:1]>.5)).float())
        start=self.voice(0.*r.voice,mode,rgb,0.*back,signal)
        v=transmit(r.voice,start,begin&speaking)
        reply=torch.where(speaking,current(self.voice.outlet(v)),self.zero_rail)
        advanced=self.voice(v,mode,rgb,current(back),signal)
        v=transmit(v,advanced,feedback&speaking)
        r=r._replace(offer=offer,consent=decision,mode=mode,voice=v)
        return local,r,reply
