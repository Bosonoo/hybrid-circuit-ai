"""V2. The whole sentence arrives as one event. Only ordinary replies are targets."""
from itertools import permutations
import numpy as np
import torch

from several_words import ROLES,FORMS,ASK,CHANGES,ACK,START,fresh,target,say
from guest_book import forbidden
from varied_fit import Broader

B = 64
POOL = 12288
SALT = 372101


class Mentions:
    def __init__(self,d,c,device):
        self.device = device
        self.old = Broader(d,c,device)
        seen = forbidden(d,c)
        placeholders = ["Zznamefirst","Zznamesecond","Zznamethird"]
        labels = list(map(c.add_word,placeholders))
        def convert(sentence,answer,m):
            row = c.ids(sentence)+c.ids(answer,True)
            assert all(row.count(x)==int(i<m) for i,x in enumerate(labels))
            return [-1-labels.index(x) if x in labels else x for x in row]
        def phrases(order,prefixes):
            return [convert(say(f,order,placeholders[:len(order)],p),ACK,len(order))
                    for p in prefixes for f in FORMS]
        self.orders = {n:np.array(list(permutations(range(4),n))) for n in (1,2,3)}
        self.intro = {n:np.array([phrases(a,[""]) for a in self.orders[n]],np.int32)
                      for n in (2,3)}
        self.edits = {n:np.array([phrases(a,CHANGES) for a in self.orders[n]],np.int32)
                      for n in (1,2)}
        self.asks = np.array([[convert(q.format(r=r),target(i,placeholders[0]),1)
                               for q in ASK] for i,r in enumerate(ROLES)],np.int32)
        rng = np.random.default_rng(SALT)
        self.names = np.asarray([c.add_word(fresh(rng,START[i%len(START)],seen,False))
                                 for i in range(POOL)],np.int32)
        assert len(set(self.names))==POOL
        self.table = torch.as_tensor(c.points(),device=device)

    def make(self,j,seed):
        rng = np.random.default_rng([SALT,j,seed])
        ri = rng.integers
        n = 2 if rng.random()<(.78 if j<750 else .18) else 3
        m = 0 if rng.random()<(.88 if j<1050 else .54) else int(ri(1,3))
        ix = ri(len(self.orders[n]),size=B)
        roles = self.orders[n][ix]
        sample = ri(POOL,size=(B,n+m))
        while True:
            bad = (np.diff(np.sort(sample),axis=1)==0).any(1)
            if not bad.any():
                break
            sample[bad] = ri(POOL,size=(bad.sum(),n+m))
        names = self.names[sample]
        current = names[:,:n].copy()
        at = np.arange(B)
        def insert(row,slots):
            row = row.copy()
            for i,col in enumerate(slots.T):
                row = np.where(row==-1-i,col[:,None],row)
            assert row.min()>=0
            return row
        intro = self.intro[n][ix,ri(len(FORMS),size=B)]
        parts = [insert(intro,current)[:,None]]
        if m:
            places = rng.random((B,n)).argsort(1)[:,:m]
            found = roles[at[:,None],places]
            match = (found[:,None]==self.orders[m][None]).all(2)
            assert (match.sum(1)==1).all()
            row = self.edits[m][match.argmax(1),ri(len(FORMS)*len(CHANGES),size=B)]
            parts.append(insert(row,names[:,n:])[:,None])
            current[at[:,None],places] = names[:,n:]
        order = rng.random((B,n)).argsort(1)
        ask = self.asks[roles[at[:,None],order],ri(len(ASK),size=(B,n))]
        answer = current[at[:,None],order]
        parts.append(np.where(ask==-1,answer[...,None],ask))
        raw = np.concatenate(parts,axis=1)
        assert raw.min()>=0 and raw.dtype==np.int32
        return raw

    def sample(self,mode,j,seed,h):
        if mode!="several":
            return self.old.sample(mode,j+54171,seed,h)
        raw = self.make(j,seed)
        h.update(raw.tobytes())
        return self.table[torch.as_tensor(raw,device=self.device).long()]
