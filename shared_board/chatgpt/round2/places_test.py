"""P1. Free generated replies and causal tests of a changing three-item situation."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK, Codec, words, load_json, save_json
from pulse import build, State, count, RETURN
from train import setup, clock
from places import Script, WORDS, reply, START, PAIRS, exchange
from speak import Stream
import world
import assess

TEST_INTRO = ("At first the {a} is on {b}.","The {a} is sitting on {b}.")
TEST_EVENT = (("The {a} and the {b} now change places.","Have the {a} and the {b} change places."),
              ("The animals on {a} and {b} now change places.","Have the ones on {a} and {b} change places."))
TEST_QUERY = (("What colour is the {a} on now please?","Where is the {a} at the moment?"),
              ("Which animal is on {a} now please?","Who is on {a} at the moment?"))
N = 384


def panels(seed,turns,held,novel,changed=False):
    script = Script(None,TEST_INTRO,TEST_EVENT,TEST_QUERY) if novel else Script()
    rng = np.random.default_rng([90656,seed,turns,int(held)])
    return script.script(rng,N,turns,held,changed)


def check():
    train = Script()
    exam = Script(None,TEST_INTRO,TEST_EVENT,TEST_QUERY)
    for k in ("tells","acts","asks"):
        assert not set(getattr(train,k).flat).intersection(getattr(exam,k).flat)
    for seed in (1,2,3):
        d = panels(seed,6,True,False)
        e = panels(seed,6,True,False,True)
        assert (d["start"]==5).all() and (panels(seed,6,False,False)["start"]<5).all()
        assert np.array_equal(d["q"],e["q"]) and np.array_equal(d["info"],e["info"])
        assert np.array_equal(d["events"][:,:-1],e["events"][:,:-1])
        assert (d["answers"][:,-1]!=e["answers"][:,-1]).all()
        assert (d["events"][:,-1]!=e["events"][:,-1]).all()
    for g in (0,1):
        for i,(u,v) in enumerate(PAIRS):
            y = exchange(START,np.full(6,g),np.full(6,i))
            assert (np.sort(y,1)==np.arange(3)).all()
            for old,new in zip(START,y):
                reference = old.copy()
                if g==0:
                    reference[u],reference[v] = old[v],old[u]
                else:
                    reference[old==u] = v
                    reference[old==v] = u
                assert np.array_equal(reference,new)
            assert np.array_equal(START,exchange(y,np.full(6,g),np.full(6,i)))
    print("Verified both kinds of event, held starts, templates and counterfactual pairs")


class Cut(Stream):
    def __init__(self,net,c,mode):
        super().__init__(net,c)
        self.mode = mode
        if mode=="loop" and net.arm=="C":
            w,b,s,z = self.fixed[1]
            w = w.clone()
            w[:,-net.think.width:] = 0.
            self.fixed[1] = (w,b,s,z)

    def step(self,prompts,state=None):
        if self.mode=="loop" and self.net.arm=="G" and state is not None:
            state = State(torch.zeros_like(state.voltage),state.matrix)
        turn = super().step(prompts,state)
        if self.mode=="matrix":
            context = turn.context.clone()
            context[:,-RETURN:] = 0.
            st = State(turn.state.voltage,torch.zeros_like(turn.state.matrix))
            return turn._replace(state=st,context=context,spelling=torch.zeros_like(turn.spelling))
        return turn


def load_model(name,c,device,prefix="P1"):
    obj = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    net = build(name[0],c,int(name[1]),device)
    net.load_state_dict(obj["model"],strict=True)
    assert obj["meta"]["params"]==count(net)
    return net.eval(),obj["meta"]


def grade(out,d,k):
    hits,exact,identified = [],[],[]
    for y,way,target in zip(out,d["direction"][:,k],d["answers"][:,k]):
        answer_words = WORDS[1-way]
        seen = [j for j,w in enumerate(answer_words) if assess.has(y,w)]
        hits.append(seen==[target])
        exact.append(y==reply(way,target))
        identified.append(seen[0] if len(seen)==1 else -1)
    return np.array(hits),np.array(exact),np.array(identified)


def table(hits,exact,d):
    result = dict(n=N,last=int(hits[:,-1].sum()),exact=int(exact[:,-1].sum()),
                  flawless=int(hits.all(1).sum()),all_hits=int(hits.sum()),answers=hits.size)
    for k in ("direction","group"):
        col = d[k][:,-1]
        result[k] = [[int(hits[col==j,-1].sum()),int((col==j).sum())] for j in (0,1)]
    return result


def play(model,d,sparse=False,pair=None,examples=None):
    st = None
    hits,precise = [],[]
    def live(prompts):
        nonlocal st
        a,st,_ = model.live(list(prompts),st)
        if examples is not None and len(examples)<20:
            examples.append([str(prompts[0]),a[0]])
        return a

    for prompts in d["info"].T:
        live(prompts)
    steps = d["q"].shape[1]
    for i in range(steps):
        if i==steps-1:
            before = st
        live(d["events"][:,i])
        if not sparse or i==steps-1:
            out = live(d["q"][:,i])
            hit,good,select = grade(out,d,i)
            hits.append(hit)
            precise.append(good)
    row = table(np.stack(hits,1),np.stack(precise,1),d)
    if pair is not None:
        q = list(d["q"][:,-1])
        changed = model.live(list(pair["events"][:,-1]),before)[1]
        after = grade(model.live(q,changed)[0],pair,-1)[0]
        empty = grade(model.live(q,None)[0],d,-1)[0]
        row.update(both=int((after&hits[-1]).sum()),swapped=int(after.sum()),erase=int(empty.sum()))
    return row


@torch.inference_mode()
def score(name,d,p,stage,device,prefix="P1",builder=load_model,panel=panels):
    c = Codec(d)
    seed = int(name[1])
    net,meta = builder(name,c,device,prefix)
    row = dict(started=clock(),name=name,meta=meta,stage=stage)
    examples = {}
    model = Stream(net,c)
    print(clock(),name,stage,flush=True)
    if stage=="language":
        assert device=="cpu"
        row["speech"] = world.speech(model,p,d,seed,examples)
    else:
        digest = hashlib.blake2b(digest_size=12)
        for key,steps,held,novel in [("familiar",6,False,False),("held",6,True,False),
                                      ("sparse",6,True,False),("wording",6,True,True),
                                      ("long",24,True,False),("deep",96,True,False)]:
            data = panel(seed,steps,held,novel)
            pair = panel(seed,steps,held,novel,True) if key=="held" else None
            examples[key] = []
            for part in ([data,pair] if pair else [data]):
                for arr in part.values():
                    digest.update(arr.tobytes())
            row[key] = play(model,data,key=="sparse",pair,examples[key])
            if key=="held":
                for kind in ("loop","matrix"):
                    row[kind] = play(Cut(net,c,kind),data)
            print(clock(),name,key,flush=True)
        row["panel_checksum"] = digest.hexdigest()
    row["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_{stage}_examples.json",examples)
    save_json(WORK/f"{prefix}_{name}_{stage}_result.json",row)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--stage",choices=["game","language"],default="game")
    args = ap.parse_args()
    setup(args.device)
    if args.names==["check"]:
        check()
    else:
        d,p = [load_json(WORK/f"{f}.json") for f in ("practice","panels")]
        for name in args.names:
            score(name,d,p,args.stage,args.device)
