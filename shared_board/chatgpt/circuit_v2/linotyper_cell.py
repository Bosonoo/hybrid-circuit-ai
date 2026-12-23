"""LINOTYPER. Scale the same evidence inside the author with sensory currents.

The three additional values stay in Activity.detected. They are not a
device veto. A raised stop logit can still lose. No task label, examiner
prompt or externally chosen destination enters this path.
"""
import torch
import numpy as np
import penrest_cell as p

MODES=("original","full","selected","silence","story")


class Intake:
    def __init__(self,source,control):
        self.source=source
        self.control=control
        self.old=source.old

    def joined(self,turn):
        if turn is None:return None
        assert turn.pieces[:2]==[0,1] and turn.pieces[-2:]==[3,2]
        ids=p.padded([turn.pieces[2:-2]])
        permission=self.control(ids,True).softmax(1)[0]
        assert permission.shape==(3,) and torch.isfinite(permission).all()
        return turn._replace(lag=np.concatenate([turn.lag,permission.detach().numpy()]))

    def see(self,*args):return self.joined(self.source.see(*args))

    def encode(self,line):return self.joined(self.source.encode(line))


class Response:
    def __init__(self,reader,current,mode):
        assert mode in MODES
        self.reader=reader
        self.current=current
        self.mode=mode

    def gather(self,x,r):
        assert r.size(1)==134
        optic,choice=self.reader.gather(x,r[:,:131])
        return torch.cat((optic,r[:,131:]),1),choice

    def initial(self,n):return self.reader.initial(n)

    def commit(self,*args):return self.reader.commit(*args)

    def currents(self,raw,optic,choice,first,tails):
        base,cue,active=self.reader.currents(raw,optic[:,:-3],choice,first,tails)
        early=self.current.add(raw,base,choice,first)
        raised=p.adjust(base,early,optic[:,-3:],first,self.mode)
        return raised,cue,active
