"""W1. Pair by a single initial word. All scoring is outside the model."""
import argparse
import sys
from pathlib import Path
from itertools import permutations
import hashlib
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from project import Spoken,StudioStream,project,TICKS
from project_words import response,SET,CHANGE,IF,ASK,GO
from picture_book import TRAIN,TEST,NAMES,picture,library
from picture_test import draw,mark,example
from lessons import words,WORK,load_json,save_json
from train import setup,clock
from joint import clip_speed
import world
from pen_test import earlier

N = 192
TELL_NEW = ("I'd like a {a} in it.","Let's put a {a} in there.","Our picture needs a {a}.",
            "Include the {a}, please.","I want to see a {a}.","Could you add a {a}?")
EDIT_NEW = ("If we included a {a}, add a {b} instead.","If there's a {a}, please use a {b}.",
            "If you put in a {a}, include a {b}.","If our picture has a {a}, switch to a {b}.",
            "If we have a {a}, change it to a {b}.","If a {a} is there, put in a {b}.")
ASK_NEW = ("What will be in the picture?","Tell me the three things we picked.",
           "What's the plan for our picture?","What are you going to draw for me?",
           "Remind me what we're drawing.","Which things did we decide to draw?")
GO_NEW = ("Go ahead and paint it.","Please draw the picture for me.","Now sketch our picture.",
          "Can you draw it now?","Draw what we chose.","Please paint that now.")
OLD = SET,IF,ASK,GO
NEW = TELL_NEW,EDIT_NEW,ASK_NEW,GO_NEW


def stories(panel,seed,p,salt=82245,forms=NEW):
    direct = panel=="D"
    n = N if direct else 2*N
    rng = np.random.default_rng([salt,seed,ord(panel)])
    desc,when,query,draw_it = forms if panel=="N" else OLD
    pairs = np.tile(list(permutations(range(3),2)),(2,1))
    rng.shuffle(pairs)
    gaps = rng.permutation(np.repeat((1,2,3),4))
    ordinary = [r["q"] for r in p["test"] if r["set"]=="new pairing"]
    lines = [[] for _ in range(n)]
    initial = np.empty((n,3),np.int32)
    goal = initial.copy()
    for k,((i,j),delta) in enumerate(zip(pairs,gaps)):
        for offset,t in enumerate(rng.permutation(TEST)):
            row = k*16+offset
            u = t.copy()
            u[j] = (t[j]+delta)%4
            initial[row],goal[row] = u,t
            v = u.copy()
            v[i] = (t[i]-delta)%4
            if not direct:
                initial[row+N],goal[row+N] = v,v
            order = rng.permutation(3)
            wording = rng.choice(desc,size=3)
            a,b = NAMES[i][t[i]],NAMES[j][t[j]]
            edit = rng.choice(CHANGE).format(a=b) if direct else rng.choice(when).format(a=a,b=b)
            gap = world.chat_lines(rng,ordinary,24) if panel=="L" else []
            rest = [edit]+gap+[str(rng.choice(query)),str(rng.choice(draw_it))]
            for r in ([row] if direct else [row,row+N]):
                lines[r] = [patt.format(a=NAMES[l][initial[r,l]]) for patt,l in zip(wording,order)]+rest
    pos = rng.uniform(0.,127.,(N,2)).astype(np.float32)
    if not direct:
        pos = np.vstack((pos,pos))
    return goal,lines,pos,initial


def check(p):
    assert not set(s.lower() for group in OLD+(CHANGE,) for s in group).intersection(
        s.lower() for group in NEW for s in group)
    assert len(TRAIN)==48 and len(TEST)==16 and not set(map(tuple,TRAIN)).intersection(map(tuple,TEST))
    for seed in [1,2,3]:
        for k in "DCNL":
            t,h,x,u = stories(k,seed,p)
            assert len(h)==(N if k=="D" else 2*N)
            assert all(len(q)==(30 if k=="L" else 6) for q in h)
            for z in h:
                assert max(len(words(q)) for q in z)<=16
                assert not any(v in words(q) for q in z[-2:] for names in NAMES for v in names)
            for block in np.split(t,len(t)//N):
                assert sorted(map(tuple,block))==sorted(list(map(tuple,TEST))*12)
            assert np.all((t[:N]!=u[:N]).sum(1)==1)
            assert np.all(u[:N].sum(1)%4!=0)
            if k=="D":
                continue
            assert np.array_equal(x[:N],x[N:]) and np.array_equal(t[N:],u[N:])
            assert np.all((u[:N]!=u[N:]).sum(1)==1)
            assert np.all((t[:N]!=t[N:]).sum(1)==2)
            for a,b in zip(h[:N],h[N:]):
                assert a[3:]==b[3:]
                av,bv = (words(" ".join(z[:3])) for z in (a,b))
                assert len(av)==len(bv) and sum(x!=y for x,y in zip(av,bv))==1
                names = {w for group in NAMES for w in group}
                condition,replacement = [w for w in words(a[3]) if w in names]
                assert condition in av and condition not in bv and replacement not in av+bv
    print("All branches balanced, held, untruncated and paired on one word.")


def converse(agent,lines,swap):
    st = None
    first = [[] for _ in range(len(lines)//N)]
    quiet = torch.ones(len(lines),dtype=torch.bool,device=agent.device)
    for j,col in enumerate(zip(*lines)):
        if swap and j==len(lines[0])-2:
            # Only exchange one population. No exchange of words or motor program.
            st = st._replace(page=st.page.roll(N,0))
        turn,eye = agent.observe(list(col),st)
        text,aux = agent.generate(turn)
        st = turn.state
        if j<len(lines[0])-1:
            # Same sign as the hand's contact output at every tick. No motion
            # tick is inserted between these consecutive speech events.
            quiet &= ~st.program[:,:,4].gt(0).any(1)
        for u,e in enumerate(first):
            e.append([col[N*u],text[N*u]])
        if j==len(lines[0])-2:
            answers = np.array(text)
            ended = np.array(aux["finished"])
    return st,eye,answers,ended,text,first,quiet.cpu().numpy()


def play(agent,state,eye,start):
    pos = torch.as_tensor(start,device=agent.device)
    hist = []
    for _ in range(TICKS+16):
        move,v,pen,state = agent.net.event(state,pos,eye,agent.motor_fixed)
        pos = (pos+clip_speed(v)*(move>0)[:,None]).clamp(0.,127.)
        hist.append(torch.cat((pos,(pen>0)[:,None]),1))
    data = torch.stack(hist,1).cpu().numpy()
    return data[:,:,:2],data[:,:,2]>0


def count_branch(key,goal,points,down,answers,ended,quiet,ref):
    target = np.array([response(t) for t in goal])
    exact = (answers==target)&ended
    r,correct = mark(points,down,picture(goal,ref),goal,per_item=True)
    both = correct&exact
    r.update(sentence=int(exact.sum()),ended=int(ended.sum()),both=int(both.sum()),
             no_ink=int(quiet.sum()),expected=target[0],actual=str(answers[0]))
    return r,both


def join(batch):
    return type(batch[0])(*(torch.cat(z) for z in zip(*batch)))


def sessions(agent,seed,p,row,examples,salt=82245,forms=NEW):
    h = hashlib.blake2b(digest_size=12)
    ref = library(320)
    for keys in ("DCA","NL"):
        rows = {}
        states,eyes,starts = [],[],[]
        for key in keys:
            t,lines,x,u = stories("C" if key=="A" else key,seed,p,salt,forms)
            for v in (t,u,x):
                h.update(v.tobytes())
            h.update(json.dumps(lines).encode())
            st,eye,*meta = converse(agent,lines,key=="A")
            rows[key] = (t,lines,*meta)
            states.append(st)
            eyes.append(eye)
            starts.append(x)
        pts,z = play(agent,join(states),join(eyes),np.concatenate(starts))
        offset = 0
        for key in keys:
            t,lines,answers,ended,reply,first,quiet = rows[key]
            success = []
            for side in range(len(t)//N):
                suffix = "" if key=="D" else ("_yes" if side==0 else "_no")
                label = key+suffix
                ix = slice(side*N,(side+1)*N)
                path,down = pts[offset:offset+N],z[offset:offset+N]
                offset += N
                def score(scene):
                    return count_branch(key,scene,path,down,answers[ix],ended[ix],quiet[ix],ref)
                goal = t[ix]
                if key=="A":
                    row["original"+suffix],_ = score(goal)
                    goal = np.roll(t,N,0)[ix]
                row[label],ok = score(goal)
                success.append(ok)
                examples[label] = dict(dialogue=first[side],target=response(goal[0]),
                                       first=example(lines[side*N][-1],reply[side*N],path[0],down[0]))
            if len(success)==2:
                row[key+"_pairs"] = int((success[0]&success[1]).sum())
        assert offset==len(pts)
    row["panels"] = h.hexdigest()


@torch.inference_mode()
def score(name,d,p,stage,device,prefix="W1",loader=project,stream=StudioStream,salt=82245,forms=NEW):
    seed = int(name[1])
    c = Spoken(d)
    if stage=="pictures":
        return draw(name,c,p,device,prefix,loader)
    net,meta = loader(name,c,device,prefix)
    agent = stream(net,c)
    row = dict(name=name,stage=stage,started=clock(),meta=meta)
    examples = {}
    print(clock(),prefix,name,stage,flush=True)
    if stage=="sessions":
        sessions(agent,seed,p,row,examples,salt,forms)
    elif stage=="language":
        assert device=="cpu"
        row["speech"] = world.speech(agent,p,d,seed,examples)
    elif stage=="retention":
        row["earlier"] = earlier(agent,seed,d,p,examples)
    else:
        raise KeyError(stage)
    row["ended"] = clock()
    file = f"{prefix}_{name}_{stage}"
    save_json(WORK/(file+"_examples.json"),examples,compact=True)
    save_json(WORK/(file+"_result.json"),row)
    print(clock(),file,"recorded",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--stage",choices=["sessions","language","retention","pictures","all","check"],default="all")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d,p = [load_json(WORK/f"{f}.json") for f in ("practice","panels")]
    if args.stage=="check":
        check(p)
    else:
        for name in args.names:
            for stage in (["sessions","pictures","retention"] if args.stage=="all" else [args.stage]):
                score(name,d,p,stage,args.device)
