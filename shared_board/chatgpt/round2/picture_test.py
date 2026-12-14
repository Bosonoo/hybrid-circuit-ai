"""M1 graded from actual pen locations. No demonstration enters the rollout."""
import sys
from pathlib import Path
import argparse
import hashlib

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json,Codec,words
from pulse import count
from picture import Gallery,load_gallery,StudioStream,TICKS
from picture_book import NAMES,TRAIN,TEST,PROMPTS,COMMENTS,picture,library,sentence,plan,DURATION,GAP,DOWN
from picture_fit import ORDERS,Pictures,losses
from joint import clip_speed
from train import setup,clock
from pen_test import score
import world

HELD = ("Please paint a {0}, a {1} and a {2}.",
        "Will you draw a {0}, a {1} and a {2}?",
        "Sketch a {0}, a {1} and a {2} for me.",
        "Can you draw a {0} with a {1} and a {2}?",
        "Please sketch the {0} and the {1} with the {2}.",
        "I want you to paint a {0}, a {1} and a {2}.")
CHAT = ("I like the {0}, the {1} and the {2}.",
        "Look at the {0}, the {1} and the {2}.",
        "Did you see the {0}, the {1} and the {2}?",
        "The {0}, the {1} and the {2} are here.")
N = 192
PANELS = ("known","triple","new","changed")


def messages(t,patterns,forms,order):
    return [sentence(patterns[k],row,ORDERS[o]) for row,k,o in zip(t,forms,order)]


def panels(seed,p,salt=61190,held=HELD,chat=CHAT):
    rng = np.random.default_rng([salt,seed])
    ri = rng.integers
    tests = {}
    for name,source,patterns in [("known",TRAIN,PROMPTS),("triple",TEST,PROMPTS),("new",TEST,held)]:
        triples = np.repeat(source,N//len(source),axis=0)
        order = ri(6,size=N)
        ix = ri(len(patterns),size=N) if name!="new" else np.arange(N)%len(patterns)
        start = rng.uniform(0.,127.,(N,2)).astype(np.float32)
        tests[name] = (triples,messages(triples,patterns,ix,order),start)
    part = rng.permutation(N)%3
    other = triples.copy()
    row = np.arange(N)
    other[row,part] = (other[row,part]+ri(1,4,size=N))%4
    tests["changed"] = (other,messages(other,patterns,ix,order),start.copy())
    ordinary = [r["q"] for r in p["test"] if r["set"]=="new pairing"]
    for k,lines in [("ordinary",world.chat_lines(rng,ordinary,384)),
                    ("statements",messages(triples,chat,ri(len(chat),size=N),ri(6,size=N)))]:
        tests[k] = (None,lines,rng.uniform(0.,127.,(len(lines),2)).astype(np.float32))
    return tests,part


def split(down):
    edges = np.diff(np.pad(down.astype(np.int8),(1,1)))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))


def mark(positions,pressed,target,triple,unaffected=None,*,per_item=False):
    # Compare 320 uniformly spaced guide points with all actual contact points.
    # No automatic completion, smoothing, rescaling, shifting or stroke alignment.
    n = len(positions)
    ok,starts = [np.zeros((n,12),bool) for _ in range(2)]
    coverage,stray = np.zeros((n,12)),np.ones((n,12))
    runs = np.zeros(n,int)
    for i,(path,down,ref) in enumerate(zip(positions,pressed,target)):
        bounds = split(down)
        runs[i] = len(bounds)
        for j,(lo,hi) in enumerate(bounds[:12]):
            trace = path[lo:hi]
            correct = ref[j]
            x,y = trace.T
            a,b = correct.T
            d2 = (x[:,None]-a)**2+(y[:,None]-b)**2
            starts[i,j] = d2[0,0]<=4.
            coverage[i,j] = (d2.min(0)<=9.).mean()
            stray[i,j] = (d2.min(1)>9.).mean()
            ok[i,j] = (starts[i,j] and d2[-1,-1]<=9. and hi<len(path) and
                       coverage[i,j]>=.90 and stray[i,j]<=.10)
    complete = ok.all(1)&(runs==12)
    objects = ok.reshape(n,3,4).all(2)
    def record(which):
        return dict(n=which.size,made=int(which.sum()))
    result = dict(n=n,whole=int(complete.sum()),twelve=int((runs==12).sum()),strokes=record(ok),
                  first=record(ok[:,:3]),last=record(ok[:,-3:]),starts=int(starts.sum()),
                  coverage=float(np.median(coverage)),stray=float(np.median(stray)),
                  by_kind={},by_scene={})
    if unaffected is not None:
        result["unaffected"] = record(objects[np.arange(3)[None]!=unaffected[:,None]])
    for fam,group in enumerate(NAMES):
        for j,k in enumerate(group):
            ix = triple[:,fam]==j
            if ix.any():
                by_kind = record(objects[ix,fam])
                by_kind["coverage"] = float(np.median(coverage[ix,4*fam:4*fam+4]))
                result["by_kind"][k] = by_kind
    for t in np.unique(triple,axis=0):
        ix = (triple==t).all(1)
        result["by_scene"][" ".join(g[i] for g,i in zip(NAMES,t))] = record(complete[ix])
    return (result,complete) if per_item else result


def example(q,text,pos,down):
    return dict(request=q,reply=text,strokes=[dict(tick=int(lo),lift=int(hi),
                points=[[round(float(x),3),round(float(y),3)] for x,y in pos[lo:hi]])
                for lo,hi in split(down)])


def checks(d,p,device):
    c = Codec(d)
    samples,parts = panels(2,p)
    known = {sentence(f,t,o) for f in PROMPTS+COMMENTS for t in TRAIN for o in ORDERS}
    known |= {row[0] for row in d["ordinary"]}
    assert not known.intersection(set(samples["triple"][1]+samples["new"][1]+samples["statements"][1]))
    assert all(len(words(q))<=16 for r in samples.values() for q in r[1])
    assert set(map(tuple,TRAIN)).isdisjoint(set(map(tuple,TEST)))
    assert len(TRAIN)==48 and len(TEST)==16 and TICKS==DURATION
    for j in range(3):
        assert len(np.unique(np.delete(TRAIN,j,1),axis=0))==16
    assert np.bincount(parts).tolist()==[64]*3
    assert np.all((samples["new"][0]!=samples["changed"][0]).sum(1)==1)
    assert np.array_equal(samples["new"][2],samples["changed"][2])
    assert len(HELD)==6 and all(np.bincount(np.arange(12)%len(HELD))==2)
    assert len(np.unique(samples["new"][0],axis=0))==16
    for i,t in enumerate(TEST):
        for j,form in enumerate(HELD):
            lines = {sentence(form,t,order) for order in ORDERS}
            assert all(samples["new"][1][12*i+j+k] in lines for k in (0,6))
    ref = picture(TEST,library(320))
    xy,z = plan(TEST)
    rs = np.tile(z[:,1],(len(TEST),1))
    good = mark(xy*48+64,rs,ref,TEST)
    bad = mark(xy*48+64,np.zeros_like(rs),ref,TEST)
    assert good["whole"]==16 and bad["whole"]==bad["starts"]==0 and bad["stray"]==1.
    ds = Pictures(d,c,device)
    data = ds.batch(233,1,hashlib.blake2b())
    sizes = []
    for arm in "CG":
        net = Gallery(arm,c,1).to(device)
        net.train()
        loss = losses(net,data)
        loss.sum().backward()
        for k,z in net.named_parameters():
            if z.requires_grad:
                assert z.grad is not None and z.grad.isfinite().all() and z.grad.abs().max()>0,k
        sizes.append([count(net),sum(z.numel() for z in net.parameters())])
        with torch.inference_mode():
            agent = StudioStream(net.eval(),c)
            turn,eye = agent.observe(["Hello."]*8)
            pos = torch.rand(8,2,device=device)*124.
            state = turn.state._replace(link=torch.zeros_like(turn.state.link))
            m,v,_,st = agent.advance(pos,state)
            a,b,_ = net.hand.step(eye,pos[:,None],state.motion,agent.motor_fixed)
            torch.testing.assert_close(m,a[:,0])
            torch.testing.assert_close(v,b[:,0])
            assert (st.pulse==1).all()
            raw = torch.load(WORK/f"J1R_joint_{arm}1.pt",map_location="cpu",weights_only=True)
            assert all(torch.equal(net.state_dict()[k].cpu(),v) for k,v in raw["model"].items())
    assert all(abs(i/j-1.)<.01 for i,j in zip(*sizes))
    print("Splits, order, dimensions, empty pen, perfect picture, gradient, original hand and voice checked.",sizes)


@torch.inference_mode()
def draw(name,c,p,device,prefix="M1",loader=load_gallery,panel=panels):
    seed = int(name[1])
    net,meta = loader(name,c,device,prefix)
    agent = StudioStream(net,c)
    row = dict(started=clock(),name=name,stage="pictures",meta=meta)
    tests,part = panel(seed,p)
    h = hashlib.blake2b(digest_size=12)
    h.update(part.tobytes())
    prompts,start,ix = [],[],{}
    for k,(triple,lines,pos) in tests.items():
        ix[k] = slice(len(prompts),len(prompts)+len(lines))
        prompts.extend(lines)
        start.append(pos)
        h.update(pos.tobytes())
        h.update(("\n".join(lines)+"\n").encode())
        if triple is not None:
            h.update(triple.tobytes())
    row["panels"] = h.hexdigest()
    pos = torch.tensor(np.concatenate(start),device=device)
    step,eye = agent.observe(prompts)
    replies = agent.generate(step)[0]
    state = step.state
    history = []
    for _ in range(TICKS+16):
        move,velocity,pen,state = net.event(state,pos,eye,agent.motor_fixed)
        goes = (move>0)[:,None]
        pos = (pos+clip_speed(velocity)*goes).clamp(0.,127.)
        history.append(torch.cat((pos,(pen>0)[:,None],goes),1))
    data = torch.stack(history,1).cpu().numpy()
    print(clock(),name,"picture rollouts complete",flush=True)
    refs = library(320)
    examples = {}
    for k,(triple,lines,_) in tests.items():
        panel_data = data[ix[k]]
        points,down,move = panel_data[:,:,:2],panel_data[:,:,2]>0,panel_data[:,:,3]>0
        if triple is None:
            row[k] = dict(n=len(lines),up=int((~down.any(1)).sum()),still=int((~move.any(1)).sum()))
            continue
        result = mark(points,down,picture(triple,refs),triple,part if k=="changed" else None)
        result["ack"] = sum(v=="Okay." for v in replies[ix[k]])
        row[k] = result
        if k=="changed":
            original = tests["new"][0]
            row["old"] = mark(points,down,picture(original,refs),original)
        examples[k] = example(lines[0],replies[ix[k]][0],points[0],down[0])
        if k=="new":
            examples["all_first"] = [example(lines[i],replies[ix[k]][i],points[i],down[i]) for i in range(0,N,12)]
    row["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_pictures_examples.json",examples,compact=True)
    save_json(WORK/f"{prefix}_{name}_pictures_result.json",row)
    print(clock(),name,"scores recorded",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--stage",default="pictures",choices=("pictures","language","retention","check"))
    args = ap.parse_args()
    setup(args.device)
    d,p = [load_json(WORK/f"{f}.json") for f in ("practice","panels")]
    if args.stage=="check":
        checks(d,p,args.device)
    else:
        for name in args.names:
            if args.stage=="pictures":
                draw(name,Codec(d),p,args.device)
            else:
                score(name,d,p,args.stage,args.device,None,"M1",load_gallery)
