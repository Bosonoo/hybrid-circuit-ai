"""A1. Rehearse earlier skills and practise the new names in context."""
import numpy as np
import torch

from guest_book import names,forbidden,PRACTICE,KNOWN,EMPTY,ACK
from lessons import Q
from varied_fit import Broader

B = 64
T = 12
POOL = 12288


class People:
    def __init__(self,d,c,device):
        self.old = Broader(d,c,device)
        self.device = device
        self.used = forbidden(d,c)
        guest,pet = "ZZSTORYGUEST","ZZSTORYPET"
        x,y = map(c.add_word,(guest,pet))
        def templates(forms,answer,missing=False):
            sentences = []
            for f in forms:
                question = c.ids(f.format(x=guest,v=pet))
                row = question+c.ids(answer.format(v=pet),True)
                assert row.count(x)==1 and row.count(y)==(0 if missing else 1)
                sentences.append([-1 if i==x else -2 if i==y else i for i in row])
            return np.asarray(sentences,np.int32)
        one,change,ask = PRACTICE
        self.books = (templates(one,ACK),templates(change,ACK),
                      templates(ask,KNOWN),templates(ask,EMPTY,True))
        rng = np.random.default_rng(715128)
        self.pool = np.asarray([[c.add_word(w) for w in names(rng,i,POOL,self.used,False)]
                               for i in range(3)])
        self.table = torch.as_tensor(c.points(),device=device)

    def make(self,j,seed):
        rng = np.random.default_rng([870921,j,seed])
        ri = rng.integers
        high = min(4,2+j//600)
        k = high if rng.random()<.7 else ri(1,high+1)
        # Distinct within a history, even if both names use the same alphabet.
        sel = ri(POOL,size=(B,2*(k+1)))
        while True:
            bad = (np.diff(np.sort(sel,1),axis=1)==0).any(1)
            if not bad.any():
                break
            sel[bad] = ri(POOL,size=(bad.sum(),sel.shape[1]))
        a,b = np.split(sel,2,axis=1)
        shared = ri(2,size=(B,1))
        guests = self.pool[2*shared,a]
        original = self.pool[1+shared,b]
        pick = ri(k,size=B)
        rows = np.arange(B)
        current = original[:,:k].copy()
        current[rows,pick] = original[:,-1]
        order = rng.random((B,k)).argsort(1)
        def fill(bank,x,y):
            table = self.books[bank]
            z = table[ri(len(table),size=x.shape)]
            return np.where(z==-1,x[...,None],np.where(z==-2,y[...,None],z))
        new = fill(0,guests[:,:k],original[:,:k])
        edit = fill(1,guests[rows,pick],original[:,-1])
        ask = fill(2,guests[rows[:,None],order],current[rows[:,None],order])
        absent = fill(3,guests[:,-1],original[:,-1])
        sequence = np.concatenate((new,edit[:,None],ask,absent[:,None]),1)
        # Sometimes move the unknown earlier amongst the questions. No
        # learner sees these indices or the positions of the changed names.
        queries = rng.random((B,k+1)).argsort(1)
        which = ri(2,size=B)>0
        sequence[which,k+1:] = sequence[rows[which,None],queries[which]+k+1]
        task = 2*k+2
        active = np.broadcast_to(np.arange(task),(B,task)).copy()
        insert = rng.random(B)<.5
        active[insert] = np.sort(rng.random((insert.sum(),T)).argsort(1)[:,:task],axis=1)
        data = self.old.mix.normal[ri(len(self.old.mix.normal),size=(B,T))].copy()
        data[rows[:,None],active] = sequence
        assert not (data<0).any()
        return data,active

    def sample(self,mode,j,seed,h):
        if mode!="guest":
            return self.old.sample(mode,j+241800,seed,h)
        raw,index = self.make(j,seed)
        for value in (raw,index):
            h.update(value.tobytes())
        return self.table[torch.as_tensor(raw,device=self.device).long()],torch.as_tensor(index,device=self.device)
