"""Interleaved practice. Only ordinary messages, three-colour frames and demonstrations."""
from itertools import permutations
from typing import NamedTuple
import numpy as np
import torch

from lessons import Q,A,ans
from contrasts import Contrasts
from rehearse import Longer
from picture_book import TRAIN,PROMPTS,COMMENTS,plan,sentence
from scenes import COLOURS,scene,mask,instructor,LOOK,FAV,SINGLE,NAMED,SAY
from steadier import MORE,CHANGE

T = 24
OLD = 20
NEW = 20
MIX = OLD+NEW


class Stimuli(NamedTuple):
    index: np.ndarray
    visible: np.ndarray
    view: tuple
    pos: np.ndarray
    active: np.ndarray
    speed: np.ndarray


class Batch(NamedTuple):
    terms: torch.Tensor
    taps: torch.Tensor
    wants: torch.Tensor
    paths: torch.Tensor
    signals: torch.Tensor
    index: torch.Tensor
    frames: torch.Tensor
    pos: torch.Tensor
    moves: torch.Tensor
    velocity: torch.Tensor


class PracticeMix(Contrasts):
    def __init__(self,d,c,device):
        super().__init__(d,c)

        def family(sentences):
            return np.array([[c.ids(s.format(v=v)) for v in COLOURS] for s in sentences],np.int32)
        self.first = self.tell
        self.update = family(CHANGE)
        self.move = [family(phrases) for phrases in (FAV,NAMED*3+MORE,SINGLE,LOOK)]
        self.checks = family(d["slots"][5]["ask"])
        self.say_fact,self.say_change = [np.array([c.ids(ans(d,5,mode).format(v=w),True)
                                                   for w in COLOURS],np.int32) for mode in (False,True)]
        self.plain,self.mention = [np.array([[c.ids(sentence(f,t,o)) for f in phrases
                                             for o in permutations(range(3))] for t in TRAIN],np.int32)
                                   for phrases in (PROMPTS,COMMENTS)]
        self.aim,self.signals = [torch.tensor(z,device=device) for z in plan(TRAIN)]
        self.device = device

    def earlier(self,rng,seed,j):
        # Same older stories. Distinct update family. Eight streams form four pairs.
        steps = Longer.batch(self,seed,170000+j)
        y = self.normal[rng.integers(len(self.normal),size=(8,T))].copy()
        for k in range(0,8,2):
            matched = self.twin(rng)
            length = matched.shape[1]
            first = int(rng.integers(T-length+1)) if rng.random()<.40 else 0
            y[k+1] = y[k]
            y[k:k+2,first:first+length] = matched
        return np.concatenate((steps,y))

    def motor(self,rng,hue):
        # Each sequence has six trials on new screens. The first two
        # are pointing requests. Mix queries and held-still events into
        # the rest, with the display independent of the stored colour.
        n = len(hue)
        k = 6
        draw = lambda m:rng.integers(m,size=n)
        other = (hue+1+draw(2))%3
        wanted = np.stack([hue,other,draw(3),draw(3),draw(3),draw(3)],1)
        modes = np.tile(np.arange(k),(n,1))
        swap = draw(3)==0
        modes[swap,:2] = modes[swap,1::-1]
        wanted[swap,:2] = wanted[swap,1::-1]
        number = np.full((n,k),3)
        number[:,2] = draw(6)>0
        number[:,3] = draw(5)>0
        number[:,4] = rng.choice((0,1,3,3),size=n)
        number[:,5] = rng.choice((0,0,1,3),size=n)
        rows = self.normal[rng.integers(len(self.normal),size=(n,k))].copy()
        for i,group in enumerate(self.move):
            r,t = np.where(modes==i)
            choice = wanted[r,t]
            rows[r,t,:Q] = group[draw(len(group)),choice]
            rows[r,t,Q:] = self.w1.ack if i!=3 else self.say[np.where(number[r,t]>0,choice,3)]
        rows[:,5,:Q] = self.checks[draw(len(self.checks)),hue]
        rows[:,5,Q:] = self.say_fact[hue]
        screen = scene(rng,n*k,False)
        view = mask(wanted.flatten(),number.flatten())
        live = ((modes<3)&(number>0)).flatten()
        pos,active,vel = instructor(rng,screen,wanted.flatten(),live)
        # Avoid a fixed stop time by independently shuffling the
        # instructor's samples within every screen.
        idx = rng.random((n*k,20)).argsort(1)
        p,m,v = (x[np.arange(n*k)[:,None],idx] for x in (pos,active,vel))
        return rows,view,screen,p,m,v

    def activities(self,rng,j):
        n = NEW
        pick = lambda k:rng.integers(k,size=n)
        r = np.arange(n)
        prev = pick(3)
        hue = (prev+1+pick(2))%3
        motors,visible,view,pos,active,vel = self.motor(rng,hue)
        # First learn another independent fact, often an invented proper
        # name. Introduce and correct a colour. Include later queries
        # even when commands, pictures and further colours intervene.
        study = self.normal[rng.integers(len(self.normal),size=(n,T))].copy()
        study[:,1,:Q] = self.first[prev]
        study[:,1,Q:] = self.say_change[prev]
        study[:,2,:Q] = self.update[pick(len(self.update)),hue]
        study[:,2,Q:] = self.say_change[hue]
        study[:,3:9] = motors
        play,taps = self.w1.game(rng,j+12000,self.normal,n=n)
        study[:,9:20] = play[:,:11]
        study[:,21,:Q] = self.checks[pick(len(self.checks)),hue]
        study[:,21,Q:] = self.say_fact[hue]
        topics = rng.choice([0,1,2,3,4,6,7],size=n)
        vals = self.values[pick(len(self.values))]
        for i,s in enumerate(topics):
            for t,u,g in ((0,self.t[s],0),(20,self.f[s],1)):
                # Mix standard and varied forms from the earlier generator.
                q = u[rng.integers(len(u))]
                if rng.random()<.25:
                    q = self.q[s,g*2,rng.integers(2048)]
                study[i,t,:Q],study[i,t,Q:] = q,self.reply[s,g]
                study[i,t][study[i,t]==-1] = vals[i]
        # Extra single-sentence pictures. The other rows include descriptions
        # without commands as negatives for unwanted drawing, as in W1.
        ids = pick(len(TRAIN))
        end = rng.permutation(n)
        direct,mentioned = end[:8],end[8:12]
        for chosen,table in ((direct,self.plain),(mentioned,self.mention)):
            study[chosen,23,:Q] = table[ids[chosen],rng.integers(table.shape[1],size=len(chosen))]
        study[direct,23,Q:] = self.w1.ack
        study[mentioned,23,Q:] = 0

        # Diversify where each trial falls. Maintain dependency order
        # (introductions and corrections before reads, edits before drawing).
        # Several orders place art or pointing first. One has the six
        # screens separated by art and incidental conversation.
        order = np.tile(np.arange(T),(n,1))
        swap = pick(2)>0
        order[swap,:2] = [1,0]
        layouts = np.array([
            list(range(T)),
            [0,1,2,3,4,7,*range(9,20),20,21,5,6,8,22,23],
            [0,1,2,3,4,7,*range(9,16),20,21,5,6,8,*range(16,20),22,23],
            [0,1,*range(9,16),2,3,4,5,6,7,8,*range(16,20),20,21,22,23],
            [*range(9,16),0,1,2,3,4,5,6,7,8,20,*range(16,20),21,22,23],
            [7,0,1,2,5,6,4,3,8,*range(9,20),21,20,22,23],
            [1,2,3,4,0,5,6,7,8,22,*range(9,20),20,21,23],
            [1,2,0,4,3,7,9,10,5,6,11,12,13,14,15,8,20,21,16,17,18,19,22,23],
        ])
        assert np.all(np.sort(layouts)==np.arange(T))
        sel = rng.choice(len(layouts),size=n,p=[.12,.22,.13,.11,.10,.12,.1,.1])
        # Keep the literal colour statement before the correction.
        order[sel>=6] = np.arange(T)
        order = order[r[:,None],layouts[sel]]
        inverse = order.argsort(1)
        idx = ((r+OLD)[:,None]*T+inverse[:,3:9]).flatten()
        taps = taps[taps[:,1]<11].copy()
        taps[:,1] += 9
        taps = np.vstack((taps,np.stack((direct,np.full(len(direct),23),ids[direct]),1)))
        taps[:,1] = inverse[taps[:,0],taps[:,1]]
        taps[:,0] += OLD
        stimuli = Stimuli(idx,visible,view,pos,active,vel)
        return study[r[:,None],order],taps,stimuli

    def records(self,seed,j):
        rng = np.random.default_rng([733218,seed,j])
        prior = self.earlier(rng,seed,j)
        more,tap,st = self.activities(rng,j)
        return np.concatenate((prior,more)),tap,st

    def batch(self,table,seed,j,h):
        data,taps,st = self.records(seed,j)
        rng = np.random.default_rng([92539,seed,j])
        rates = np.array([.04]*6+[.007]*6+[.002]*8+[0.]*NEW,np.float32)
        noise = rng.random(data[:,:,:Q].shape,dtype=np.float32)<rates[:,None,None]
        noise[13:20:2] = noise[12:20:2]
        for x in (data,noise,taps,st.index,st.visible,*st.view,st.pos,st.active,st.speed):
            h.update(x.tobytes())
        tensor = lambda v:torch.as_tensor(v,device=table.device)
        x = table[tensor(data).long()]
        raw = x[:,:,:Q,0]
        raw.masked_fill_(tensor(noise)&raw.ne(0),1)
        i,t,k = tensor(taps).long().T
        pick = i*T+t
        want = self.aim.new_zeros(len(data)*T,1)
        want[pick] = 1.
        return Batch(x,pick,want,self.aim[k],self.signals[None].expand(len(k),-1,-1),tensor(st.index),
                     st.view.raster(st.visible,table.device),tensor(st.pos),tensor(st.active),tensor(st.speed))
