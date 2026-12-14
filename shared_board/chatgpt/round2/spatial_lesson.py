"""O1 practice. Only current ordinary user text goes to the model.
All indices, choices, demonstrations and desired replies live on the teacher side.
"""
import numpy as np
import torch
from lessons import Q
from spatial_book import (compile_rows,GRAMMAR,N,TRAIN,held,teacher)
from social_course import Practice
from picture_book import TRAIN as ART,PROMPTS,sentence,plan
from scenes import NAMED,COLOURS

B,T = 104,9
S,D,H = 16,40,80
FRAMES = 232


class Studio:
    def __init__(self,d,c,device,grammar=GRAMMAR):
        self.t = compile_rows(c,grammar)
        self.usual = np.asarray([c.ids(q)+c.ids(a,True) for q,a,f in d["ordinary"]],np.int32)
        self.extra = Practice(d,c)
        self.ack = np.array(c.ids("Okay.",True))
        self.request = np.array([[c.ids(sentence(k,src,(0,1,2))) for k in PROMPTS] for src in ART])
        self.nudge = np.array([c.ids(t.format(v=x)) for t in NAMED for x in COLOURS])
        self.device = device
        self.table = torch.tensor(c.points(),device=device)
        self.act,self.pen = [torch.tensor(x,device=device) for x in plan(ART)]

    def rows(self,j,seed):
        rng = np.random.default_rng([357119,j,seed])
        ri = rng.integers
        library = self.t
        rows = self.usual[ri(len(self.usual),size=(B,T))].copy()
        z = rng.random((B,T))<.25
        rows[z] = self.extra.ordinary(rng,(int(z.sum()),))
        # Most direct prompts start from rest. Sometimes approach after
        # several replies. End every history with an unlabelled request.
        where = ri(4,size=H)
        shapes = TRAIN[ri(len(TRAIN),size=H)].copy()
        shapes[:S,1] = -1
        a,b = shapes.T
        one,two,first,change,ask,note,mention = library
        rows[:H,-1,Q:] = self.ack
        rows[:S,-1,:Q] = one[ri(len(one),size=S),a[:S]]
        rows[S:D,-1,:Q] = two[ri(len(two),size=D-S),a[S:D],b[S:D],where[S:D]]
        rows[D:H,-1,:Q] = ask[ri(len(ask),size=H-D),where[D:H]]
        # Correct one member of the pair, in either introduction order.
        m = H-D
        slot = ri(2,size=m)
        prior = shapes[D:].copy()
        ix = np.arange(m)
        other = prior[ix,1-slot]
        final = prior[ix,slot]
        new = (other+ri(2,N-1,size=m))%N
        while (new==final).any():
            bad = (new==final)
            new[bad] = (other[bad]+ri(2,N-1,size=int(bad.sum())))%N
        if j>900:
            keep = rng.random(m)<.13
            new[keep] = final[keep]
        prior[ix,slot] = new
        assert not held(*prior.T).any() and (prior[:,0]!=prior[:,1]).all()
        assert ((b[S:]!=a[S:])&~held(a[S:],b[S:])).all()
        role = ri(2,size=m)
        order = np.stack((role,1-role),1)
        segment = np.tile(np.array([0,1,2]),(m,1))
        if j>600:
            delayed = ri(2,size=m)>0
            segment[delayed] = np.sort(rng.random((m,T-1)).argsort(1)[:,:3],axis=1)[delayed]
        for n in range(2):
            w = order[:,n]
            rows[ix+D,segment[:,n],:Q] = first[ri(len(first),size=m),prior[ix,w],w]
        rows[ix+D,segment[:,2],:Q] = change[ri(len(change),size=m),final,slot]
        rows[ix[:,None]+D,segment,Q:] = self.ack
        # Mentions are pen-up demonstrations. They have no particular
        # spoken target. Rehearse active old scenes and ordinary speech.
        i,k = TRAIN[ri(len(TRAIN),size=8)].T
        rows[H:H+8,-1,:Q] = note[ri(len(note),size=8),i,k,ri(4,size=8)]
        rows[H+8:H+12,-1,:Q] = mention[ri(len(mention),size=4),ri(N,size=4)]
        rows[H:H+12,-1,Q:] = 0
        old = ri(len(ART),size=8)
        rows[-12:-4,-1,:Q] = self.request[old,ri(self.request.shape[1],size=8)]
        rows[-4:,-1,:Q] = self.nudge[ri(len(self.nudge),size=4)]
        rows[-12:,-1,Q:] = self.ack
        # Interior pickup trials, including immediate post-correction
        # queries, occur without an external mask. We remove fillers by
        # moving a complete segment to the front, not by padding clocks.
        dest = np.full(B,T-1)
        early = np.r_[np.arange(D),np.arange(H,B)]
        dest[early] = rng.choice([0,1,2,T-1],size=len(early),p=[.55,.10,.10,.25])
        head = (segment[:,2]==2)&(ri(3,size=m)!=0)
        dest[D:H][head] = 3
        for group in np.unique(dest):
            if group!=T-1:
                rows[dest==group,group] = rows[dest==group,-1]
                rows[dest==group,-1] = self.usual[ri(len(self.usual),size=(dest==group).sum())]
        return rows,dest,old,shapes,where

    def batch(self,j,seed,h):
        rows,dest,old,shapes,where = self.rows(j,seed)
        xy,pen = teacher(shapes[:,0],shapes[:,1],where)
        for v in (rows,dest,old,xy,pen):
            h.update(v.tobytes())
        to = lambda v:torch.as_tensor(v,device=self.device)
        want = torch.zeros((B,T),device=self.device)
        live = to(np.r_[np.arange(H),np.arange(B-12,B-4)])
        target = to(dest)
        want[live,target[live]] = 1.
        return (self.table[to(rows).long()],target,want,to(xy),to(pen),
                self.act[to(old),:FRAMES],self.pen[:FRAMES])
