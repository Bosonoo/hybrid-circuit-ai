"""IX. Matched interventions on copies of the state, without altering the candidate."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json,ans
from train import setup,clock
from companion import Session,Spoken,load
from sequence import B,History,names,FAV,FRESH,COLOURS,scene,mask,TELL,CORRECT
from project_test import stories,N,response,play,join,count_branch,library
import world

SALTS = (31322,761942)
POINTS = ("correction","favourite","named","chat","picture","dog","matrices","feedback")
CHANGES = ("intact","page","volts","rest")


@torch.inference_mode()
def replay(system,d,p,seed,salt):
    rng = np.random.default_rng([salt,seed])
    net,c = system.net,Spoken(d)
    user = History(system)
    a = rng.integers(3,size=B)
    new = (a+rng.integers(1,3,size=B))%3
    other = (new+rng.integers(1,3,size=B))%3
    values = names(rng,c,d)
    user.hear([f"My dog is called {v}." for v in values])
    user.hear(world.colour_lines(TELL,a))
    user.hear(world.colour_lines(CORRECT,new))
    first = user.state
    probes = {}
    request = ["What is my favourite colour?"]*B
    want,wrong = [np.array([ans(d,5).format(v=COLOURS[i]) for i in indices]) for indices in (new,other)]

    def record(label,state,text,end):
        correct,foil = (end&(text==t) for t in (want,wrong))
        probes[label] = dict(correct=int(correct.sum()),requested=int(foil.sum()),
                             other=B-int(correct.sum()+foil.sum()),first=str(text[0]),
                             drift=float((state.matrix-first.matrix).norm(dim=(-2,-1)).mean()))

    def probe(label,state):
        # Observe returns a new state, which is never carried into the next prompt.
        turn,_ = system.observe(request,state)
        words,info = system.generate(turn)
        record(label,state,np.array(words),np.array(info["finished"]))

    probe("correction",first)
    for k,x,forms in (("favourite",new,FAV),("named",other,FRESH)):
        s = scene(rng,B,True)
        q,_ = world.phrases(rng,forms,x)
        world.input_hash(user.hash,s,x,q)
        rgb = s.raster(mask(x,np.full(B,3)),system.device)
        user.hear(q,rgb)
        probe(k,user.state)
    ordinary = [r["q"] for r in p["test"] if r["set"]=="new pairing"]
    user.hear(world.chat_lines(rng,ordinary,B))
    before = user.state
    probe("chat",before)
    t,lines,_,_ = stories("C",seed,p,salt+619)
    pick = list(range(B//2))+list(range(N,N+B//2))
    goal = t[pick]
    prompts = [list(q) for q in zip(*(lines[k] for k in pick))]
    states,eyes,out = [],[],[]
    start = rng.uniform(0.,127.,(B,2)).astype(np.float32)
    rest = net.start(B)
    alternatives = (before,before._replace(page=rest.page),
                    before._replace(voltage=rest.voltage,intention=rest.intention),rest)
    for i,initial in enumerate(alternatives):
        branch = user if i==0 else History(system)
        branch.state = initial
        quiet = torch.ones(B,dtype=torch.bool,device=system.device)
        for j,col in enumerate(prompts):
            text,ended,eye = branch.hear(col)
            if j==4:
                summary,finished = text,ended
            if j<5:
                quiet &= ~branch.state.program[:,:,4].gt(0).any(1)
        states.append(branch.state)
        eyes.append(eye)
        out.append((summary,finished,quiet.cpu().numpy()))
    probe("picture",user.state)
    dog,ends,_ = user.hear(["What is my dog called?"]*B)
    saved = ends&(dog==np.array([ans(d,0).format(v=v) for v in values]))
    last = user.state
    hue,ends,_ = user.hear(request)
    record("dog",last,hue,ends)
    probe("matrices",last._replace(matrix=first.matrix))
    probe("feedback",last._replace(voltage=first.voltage))
    pts,z = play(system,join(states),join(eyes),np.tile(start,(len(states),1)))
    ref = library(320)
    hand = {}
    for i,k in enumerate(CHANGES):
        subset = slice(i*B,(i+1)*B)
        line,_ = count_branch(k,goal,pts[subset],z[subset],*out[i],ref)
        shift = ((states[i].program[:,:,:2]-states[-1].program[:,:,:2])@states[i].axes).norm(dim=-1)
        hand[k] = {u:line[u] for u in ("whole","sentence","both","no_ink","starts","twelve")}
        hand[k].update(max_px=float(shift.max()),median_peak_px=float(shift.amax(1).median()),
                       moved_one=int((shift.amax(1)>1.).sum()))
    assert B==128 and hand["rest"]["max_px"]==0 and list(probes)==list(POINTS)
    return dict(panels=user.hash.hexdigest(),salt=salt,n=B,summary=hand["intact"]["sentence"],
                exact_name=int(saved.sum()),exact_colour=probes["dog"]["correct"],language=probes,
                hand=hand,old_page=float(before.page.flatten(1).norm(dim=1).median()),
                first=user.examples[0],desired=want[0],competing=wrong[0])


def run(names,device):
    setup(device)
    d,p = [load_json(WORK/f"{n}.json") for n in ("practice","panels")]
    c = Spoken(d)
    for name in names:
        baseline = load_json(WORK/f"I1_{name}_sequence_result.json")
        net,meta = load(name,c,device)
        assert meta==baseline["meta"]
        start = clock()
        session = Session(net,c)
        r = replay(session,d,p,int(name[1]),SALTS[0])
        for k in ("panels","summary","exact_name","exact_colour"):
            assert r[k]==baseline[k],(k,r[k],baseline[k])
        b = replay(session,d,p,int(name[1]),SALTS[1])
        assert r["panels"]!=b["panels"]
        save_json(WORK/f"IX_{name}_result.json",dict(name=name,meta=meta,started=start,ended=clock(),U=r,fresh=b))
        print(clock(),name,"diagnostic saved",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    run(args.runs,args.device)
