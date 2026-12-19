"""RIBBON policy. Optical receipt and a single pending word piece, no document."""
from pathlib import Path
from typing import NamedTuple
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from galley_cell import Galley
from keyway_cell import Pen,align,line,colour,locate,lattice,symbols
from ribbon_port import RETURN,SheetAlphabet,initialize,choose


class LiveSheet(NamedTuple):
    language:tuple
    memory:Pen
    row:int
    pending:int
    rng:torch.Tensor
    opening:bool
    fault:int


def observe(w,rgb):
    glyphs=line(w,rgb,143)
    if glyphs is None or len(glyphs)>64:
        return None
    data=rgb[143:159,632:664,1].reshape(16,4,8).transpose(1,0,2)
    num=align(w,data)-16
    if (num<0).any() or (num>9).any():
        return None
    return int(num.astype(np.int32).dot([1000,100,10,1])),glyphs


def return_cap(rgb):
    area=rgb[204:430]
    y,x=np.where((area[:,:,0]==102)&(area[:,:,1]==52)&(area[:,:,2]==147))
    if len(x)<500 or x.max()-x.min()!=24 or y.max()-y.min()!=24:
        return None
    return np.array([x.min()+12,y.min()+216],np.float32)


def predicted(row,visible,next_symbol):
    if next_symbol==RETURN:
        return (row+1)%10000,visible[:0]
    more=len(visible)==64
    return (row+int(more))%10000,np.append(visible[:0] if more else visible,np.int16(next_symbol))


class Ribbon(Galley):
    def __init__(self,root,tag):
        super().__init__(root,tag)
        self.port=SheetAlphabet(root/"v2books"/"edition1"/"alphabet.json")
        self.seed=int(tag[-1])

    def birth(self):
        return LiveSheet((),self.initial(),0,-1,initialize(self.seed),True,0)

    def silent(self,st,code=0):
        return np.zeros(3,np.float32),st._replace(fault=code)

    def propose(self,st,scores):
        k,rng=choose(scores,st.rng,self.port.mask)
        st=st._replace(rng=rng,memory=st.memory._replace(index=0),pending=k)
        if k==3:
            _,live=self.net(torch.tensor([[k]]),st.language)
            st=st._replace(language=live)
        return st

    def open(self,rgb,st):
        q=line(self.w,rgb,68)
        board=lattice(rgb)
        enter=return_cap(rgb)
        if q is None or not len(q) or board is None or enter is None:
            return None
        labels=symbols(self.w,rgb,board)
        row=observe(self.w,rgb)
        if labels is None or row is None or row[0] or len(row[1]):
            return None
        prompt=([0] if not st.language else [])+[1,*self.port.encode(q),3,2]
        if not st.language:
            val,history=self.net(torch.tensor([prompt]))
        else:
            history=st.language
            for code in prompt:
                val,history=self.net(torch.tensor([[code]]),history)
        pen=self.initial()._replace(place=np.vstack((board,enter)),memory=st.memory.memory,
                                   keys=np.append(labels,np.int16(RETURN)),phase=1)
        return self.propose(st._replace(memory=pen,language=history,opening=False,row=0),val[0,-1])

    def emit(self,st,aim,pos,down):
        cmd,pen=self.drive(st.memory,aim,pos,down)
        return cmd,st._replace(memory=pen)

    def feedback(self,rgb,st):
        p=st.memory
        viewed=observe(self.w,rgb)
        if viewed is None:
            return st._replace(fault=7)
        row,seen=viewed
        seq=self.port.output[st.pending]
        want,after=predicted(st.row,p.expected,int(seq[p.index]))
        if want==row and np.array_equal(seen,after):
            i=p.index+1
            new=st._replace(row=row,memory=p._replace(expected=seen,index=i,clock=0))
            if i<len(seq):
                return new
            val,h=self.net(torch.tensor([[st.pending]]),st.language)
            return self.propose(new._replace(language=h),val[0,-1])
        if row!=st.row or not np.array_equal(p.expected,seen):
            return st._replace(fault=8)
        if p.clock<=48:
            return st._replace(memory=p._replace(clock=p.clock+1))
        return st._replace(memory=p._replace(clock=0,retries=p.retries+1))

    def act(self,rgb,st):
        if st.fault:
            return self.silent(st,st.fault)
        focus=colour(rgb)
        if focus<0:
            return self.silent(st._replace(opening=True))
        if st.opening:
            new=self.open(rgb,st) if not focus else None
            if new is None:
                return self.silent(st,1)
            st=new
        point=locate(rgb)
        if point is None:
            return self.silent(st,2)
        pos,down=point
        p=st.memory
        if p.phase==1:
            if not focus:
                a,b=np.where((rgb[127:185,:,0]==46)&(rgb[127:185,:,1]==100))
                if len(b)<200:
                    return self.silent(st,3)
                return self.emit(st,np.array([b.mean(),a.mean()+127],np.float32),pos,down)
            p=p._replace(phase=2,held=0)
        if not focus:
            return self.silent(st,4)
        if p.held and not down:
            if p.next_key==95:
                shifted=symbols(self.w,rgb,p.place[:50])
                if shifted is None:
                    return self.silent(st,5)
                p=p._replace(phase=3,held=0,marks=np.append(shifted,np.int16(RETURN)))
            elif p.next_key==96:
                return self.silent(st,6)
            else:
                p=p._replace(phase=2,held=0,clock=1)
        st=st._replace(memory=p)
        if p.clock:
            st=self.feedback(rgb,st)
            p=st.memory
            if st.fault or p.clock:
                return self.silent(st,st.fault)
        desired=96 if st.pending==3 else int(self.port.output[st.pending][p.index])
        board=p.keys if p.phase==2 else p.marks
        key=np.flatnonzero(board==desired)
        if not len(key) and p.phase==2:
            desired=95
            key=np.flatnonzero(board==desired)
        if len(key)!=1:
            return self.silent(st,9)
        return self.emit(st._replace(memory=p._replace(next_key=desired)),p.place[int(key[0])],pos,down)
