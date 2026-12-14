"""I1 U. Follow one hand, its words and all its internal state through a changing world."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json,ans
from companion import Session,Spoken,load
from train import clock,setup
from v10_world import referee,BLOBS
from eye_test import Agent
from scenes import TELL,CORRECT,FAV,COLOURS,scene,mask
from joint import clip_speed,SIDE
from project_test import stories,N,mark,example,picture,library,response,TICKS
from refer_panels import coin
from steady_test import FRESH
import world

B = 128
QUIET = 60
REST = 16
POINT = 150


class Carry(Agent):
    def __init__(self,system,incoming):
        self.system = system
        self.state = incoming
        self.sample = []
        self.first = hashlib.blake2b(digest_size=12)
        self.t = 0

    def __call__(self,frames,on,off,worlds):
        # Keep the simulator's hand position at the last world step. This
        # reference is never handed to the model. No access to the guide.
        self.worlds = worlds
        return super().__call__(frames,on,off,worlds)

    def hand(self):
        return torch.as_tensor(np.array([w.pos for w in self.worlds],np.float32),device=self.system.device)


class Paper:
    """Rasterize the agent's own ink in the simulator, with no goal or shape input."""
    def __init__(self,pos):
        self.frame = pos.new_full((len(pos),SIDE,SIDE),.5)
        self.line = torch.linspace(0.,1.,13,device=pos.device)[None,:,None]
        self.off = torch.tensor([[0,0],[1,0],[-1,0],[0,1],[0,-1]],device=pos.device)

    def add(self,a,b,down):
        points = a[:,None]+self.line*(b-a)[:,None]
        xy = (points.round().long()[:,:,None,:]+self.off).clamp(0,SIDE-1)
        ix = (xy[...,1]*SIDE+xy[...,0]).flatten(1)
        shade = .5-.45*down.float().unsqueeze(1)
        self.frame.flatten(1).scatter_reduce_(1,ix,shade.expand_as(ix),reduce="amin",include_self=True)


def step(pos,move,v):
    return (pos+(move>0)[:,None]*clip_speed(v)).clamp(0.,127.)


class History:
    def __init__(self,system):
        self.system = system
        self.dev = system.device
        self.state = system.net.start(B)
        self.examples = [[],[]]
        self.hash = hashlib.blake2b(digest_size=12)
        self.wait = []
        self.stopped = []

    def hear(self,lines,frame=None):
        self.hash.update(json.dumps(lines).encode())
        turn,eye = self.system.observe(lines,self.state,frame=frame)
        self.state = turn.state
        words,aux = self.system.generate(turn)
        for j,r in enumerate((0,B//2)):
            self.examples[j].append([lines[r],words[r]])
        return np.array(words),np.array(aux["finished"]),eye

    def stay(self,lines,frame=None):
        words,ended,eye = self.hear(lines,frame)
        bad = torch.zeros(B,2,dtype=torch.bool,device=self.dev)
        for _ in range(QUIET):
            m,v,pen,self.state = self.system.net.event(self.state,self.pos,eye,
                                                      self.system.motor_fixed,self.system.visual)
            bad |= torch.stack((m>0,pen>0),1)
            self.pos = step(self.pos,m,v)
        self.wait.append(bad)
        return words,ended

    def point(self,rng,which,phrases):
        # The display itself is independent of the responding system.
        view = scene(rng,B,True)
        q,_ = world.phrases(rng,phrases,which)
        world.input_hash(self.hash,view,which,q)
        rgb = view.raster(mask(which,np.full(B,3)),self.dev)
        _,_,eye = self.hear(q,rgb)
        goal = torch.as_tensor(view.goals(which),device=self.dev)
        di,contact = [],[]
        for _ in range(POINT):
            m,v,pen,self.state = self.system.net.event(self.state,self.pos,eye,
                                                      self.system.motor_fixed,self.system.visual)
            self.pos = step(self.pos,m,v)
            di.append((self.pos-goal).norm(dim=-1))
            contact.append(pen>0)
        error = torch.stack(di,1)
        held = (error[:,-10:]<=1.5).all(1)
        close = (error[:,-10:]<=1.).all(1)
        ink = torch.stack(contact,1).any(1)
        self.stopped.append(dict(n=B,held=int(held.sum()),within_one=int(close.sum()),ink=int(ink.sum())))
        return held.cpu().numpy()

    def paint(self,lines):
        paper = Paper(self.pos)
        ok,ended,_ = self.hear(lines,paper.frame)
        out = []
        for _ in range(TICKS+REST):
            m,v,pen,self.state = self.system.advance(self.pos,self.state,paper.frame)
            before = self.pos
            self.pos = step(self.pos,m,v)
            paper.add(before,self.pos,pen>0)
            out.append(torch.cat((self.pos,(pen>0)[:,None]),1))
        result = torch.stack(out,1).cpu().numpy()
        return result[:,:,:2],result[:,:,2]>0,paper.frame,ok,ended


def names(rng,c,d):
    used = {w.lower() for w in c.pool}|{v.lower() for v in d["novel"]}
    used.update(v.lower() for family in d["values"] for v in family)
    result = []
    while len(result)<B:
        x = coin(rng)
        if x not in used:
            result.append(x.capitalize())
            used.add(x)
    return result


@torch.inference_mode()
def uninterrupted(vd,name,d,p,device,prefix="I1",loader=load,system=Session,salt=31322,bench=41509):
    seed = int(name[1])
    rng = np.random.default_rng([salt,seed])
    c = Spoken(d)
    net,meta = loader(name,c,device,prefix)
    user = History(system(net,c))
    row = dict(name=name,started=clock(),meta=meta,blobs=BLOBS,bench=bench,n=B)
    a = rng.integers(3,size=B)
    new = (a+rng.integers(1,3,size=B))%3
    other = (new+rng.integers(1,3,size=B))%3
    values = names(rng,c,d)
    user.hear([f"My dog is called {v}." for v in values])
    user.hear(world.colour_lines(TELL,a))
    user.hear(world.colour_lines(CORRECT,new))
    stage = Carry(user.system,user.state)
    result = vd.run_bench(stage,B=B,T=900,seed=bench)
    assert stage.t==900
    row["vision"] = result
    user.state,user.pos = stage.state,stage.hand()
    # A new screen is presented at the same physical hand position.
    colour = user.point(rng,new,FAV)
    named = user.point(rng,other,FRESH)
    row["remembered"],row["named"] = user.stopped
    ordinary = [r["q"] for r in p["test"] if r["set"]=="new pairing"]
    user.stay(world.chat_lines(rng,ordinary,B))
    t,lines,_,_ = stories("C",seed,p,salt+619)
    pick = list(range(B//2))+list(range(N,N+B//2))
    goal = t[pick]
    for part in (goal[:B//2],goal[B//2:]):
        _,counts = np.unique(part,axis=0,return_counts=True)
        assert counts.tolist()==[4]*16
    prompts = [list(q) for q in zip(*(lines[k] for k in pick))]
    for col in prompts[:4]:
        user.stay(col)
    text,finished = user.stay(prompts[4])
    said = finished&(text==np.array([response(v) for v in goal]))
    path,down,canvas,ack,end = user.paint(prompts[5])
    drawing,made = mark(path,down,picture(goal,library(320)),goal,per_item=True)
    row["drawing"] = drawing
    dog,ends = user.stay(["What is my dog called?"]*B,canvas)
    saved_name = ends&(dog==np.array([ans(d,0).format(v=v) for v in values]))
    hue,ends = user.stay(["What is my favourite colour?"]*B,canvas)
    saved_colour = ends&(hue==np.array([ans(d,5).format(v=COLOURS[i]) for i in new]))
    wait = torch.stack(user.wait,1)
    quiet = ~(wait.any(2))
    all_six = colour&named&said&made&saved_name&saved_colour
    row.update(quiet=int(quiet.sum()),quiet_n=quiet.numel(),false_ink=int(wait[:,:,1].sum()),
               moved=int(wait[:,:,0].sum()),exact_name=int(saved_name.sum()),exact_colour=int(saved_colour.sum()),
               summary=int(said.sum()),ack=int(((ack=="Okay.")&end).sum()),complete=int(all_six.sum()),
               plus_quiet=int((all_six&quiet.all(1).cpu().numpy()).sum()),panels=user.hash.hexdigest(),
               messages=len(user.examples[0]),ticks=900+2*POINT+len(user.wait)*QUIET+TICKS+REST,ended=clock())
    assert row["messages"]==14 and row["quiet_n"]==8*B and row["ticks"]==3104
    examples = [dict(facts=user.examples[i],wanted=response(goal[j]),
                     picture=example(prompts[5][j],str(ack[j]),path[j],down[j]),complete=bool(all_six[j]))
                for i,j in enumerate((0,B//2))]
    save_json(WORK/f"{prefix}_{name}_sequence_examples.json",examples,compact=True)
    save_json(WORK/f"{prefix}_{name}_sequence_result.json",row)
    print(clock(),name,"sequence recorded",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    vd = referee()
    d,p = [load_json(WORK/f"{n}.json") for n in ("practice","panels")]
    for name in args.runs:
        uninterrupted(vd,name,d,p,args.device)
