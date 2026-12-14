"""TH. Catch the two inputs to the final speech blend on the actual transition."""
from pathlib import Path
import argparse
import hashlib
from collections import defaultdict
import sys
import json

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json,words,Q
from project import Spoken
from companion import Session,load as plain
from alias_model import Linked,load as linked
from train import clock,setup
from assess import names,has

FORM = ("Let's talk about the {w}.","I'm interested in the {w}.","My next question is about the {w}.")
SALT = 216045
FIELDS = {"voltage":("voltage",),"matrix":("matrix",),"intention":("intention",),
          "association":("metric","coupling")}


def signature(o):
    return hashlib.blake2b(json.dumps(o,sort_keys=True,ensure_ascii=True).encode(),digest_size=16).hexdigest()


def pairs(d,p):
    original = [x for x in p["test"] if x["set"]=="new pairing" and "follow" in x]
    assert len(original)==234
    index = defaultdict(list)
    for x in original:
        index[x["follow"]].append(x)
    key = lambda s:tuple(w.lower() for w in words(s) if w[0].isalpha())
    practice = {key(q) for q,a,fol in d["ordinary"]}|{key(f[2]) for q,a,f in d["ordinary"] if f}
    rng = np.random.default_rng(SALT)
    picked = []
    for label,members in sorted(index.items()):
        rng.shuffle(members)
        while len(members)>1:
            x,y = members.pop(),members.pop()
            assert not set(x["words"])&set(y["words"])
            for row,other in ((x,y),(y,x)):
                assert not names(row["words"][0],other)
            picked.append((x,y))
    assert len(picked)==sum(v//2 for v in [sum(r["follow"]==k for r in original) for k in index])
    out = []
    for side in (0,1):
        for form in FORM:
            for pair in picked:
                row = pair[side]
                plural = has(row["follow"],"they") or has(row["follow"],"them")
                noun = row["words"][-int(plural)]
                first = form.format(w=noun)
                assert len(words(first))<=Q and key(first) not in practice,first
                out.append(dict(row,other_pattern_q=first))
    half = len(out)//2
    assert all(x["follow"]==y["follow"] and x["other_pattern_q"]!=y["other_pattern_q"]
               for x,y in zip(out,out[half:]))
    return {"old":original,"paired":out}


class Capture(TorchFunctionMode):
    """Read-only measurement for one final torch.lerp. Observe the exact
    tensors of the matching operation, without reconstructing the first
    input by division or running any part of the transition twice.
    """
    def __init__(self):
        super().__init__()
        self.voice,self.prior,self.amount = None,None,None

    def tap(self,layer,inputs,result):
        self.voice = result.voice
        self.amount = result.amount

    def __torch_function__(self,func,types,args=(),kwargs=None):
        if func is torch.lerp and self.voice is not None and args[1] is self.voice:
            assert self.prior is None
            self.prior = args[0]
        return func(*args,**(kwargs or {}))


def code(binary):
    return "".join(str(int(v)) for v in binary)


def branches(agent,st,prompts,new):
    if not new:
        t = agent.step(prompts,st)
        return t,t,None
    handle = Capture()
    hook = agent.net.relations.register_forward_hook(handle.tap)
    try:
        with handle:
            t = agent.step(prompts,st)
    finally:
        hook.remove()
    assert handle.prior is not None
    assert torch.equal(t.context,torch.lerp(handle.prior,handle.voice,handle.amount))
    return t,t._replace(context=handle.prior),handle.amount[:,0].tolist()


def outcomes(rows,answers,ending,paired):
    n = len(rows)
    rec = dict(n=n,spoken=signature([answers,ending]),done=code(ending),
               topic=code(names(y,x) for x,y in zip(rows,answers)),
               exact=code(y==x["answer"] and end for x,y,end in zip(rows,answers,ending)))
    if paired:
        half = n//2
        rec["other"] = code(names(y,x) for x,y in zip(rows[half:]+rows[:half],answers))
    return rec


def score(agent,rows,paired,new,branch_test=branches):
    n = len(rows)
    half = n//2
    indices = (0,half,1,half+1) if paired else (0,1,2,3)
    start = [r["other_pattern_q"] for r in rows]
    prompts = [r["follow"] for r in rows]
    first,st,_ = agent.live(start)
    changes = ["live"]
    if paired:
        changes += [k for k in FIELDS if new or k!="association"]
    data = dict(inputs=signature(rows),events={},signals={})
    sample = [dict(ask=start[i],first=first[i],follow=prompts[i],
                   topic=rows[i]["words"],reference=rows[i]["answer"],outputs={}) for i in indices]
    for mode in changes:
        fields = FIELDS.get(mode,())
        state = st._replace(**{key:getattr(st,key).roll(half,0) for key in fields}) if fields else st
        now,prior,gate = branch_test(agent,state,prompts,new)
        if gate is not None:
            data["signals"][mode]=dict(mean=sum(gate)/n,high=sum(v>=.5 for v in gate),
                                       saturated=sum(v>=.9 for v in gate))
        for label,turn in ([(mode,now),(mode+"_remove",prior)] if new else [(mode,now)]):
            replies,info = agent.generate(turn)
            data["events"][label] = outcomes(rows,replies,info["finished"],paired)
            for e,i in enumerate(indices):
                sample[e]["outputs"][label] = [replies[i],info["finished"][i]]
    return data,sample


@torch.inference_mode()
def run(name,labels,d,world):
    for tag in labels:
        new = tag!="I1R"
        c = Spoken(d)
        net,meta = (linked if new else plain)(name,c,"cpu",tag)
        agent = (Linked if new else Session)(net,c)
        row = dict(started=clock(),name=name,source=tag,meta=meta,salt=SALT)
        row["old"],left = score(agent,world["old"],False,new)
        item = load_json(WORK/f"{tag}_{name}_language_result.json")
        assert meta==item["meta"]
        entry = row["old"]["events"]["live"]
        assert abs(100*entry["topic"].count("1")/entry["n"]-item["speech"]["chat"]["T1"])<1.e-8
        row["paired"],right = score(agent,world["paired"],True,new)
        row["ended"] = clock()
        save_json(WORK/f"TH_{tag}_{name}_result.json",row)
        save_json(WORK/f"TH_{tag}_{name}_examples.json",dict(old=left,paired=right))
        print(clock(),tag,name,"recorded",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--labels",nargs="+",default=["I1R","H1R"])
    args = ap.parse_args()
    setup("cpu")
    d,p = [load_json(WORK/f"{v}.json") for v in ("practice","panels")]
    world = pairs(d,p)
    print(len(world["paired"])//2,"held pairs",signature(world["paired"]))
    if args.names==["check"]:
        rows = world["paired"]
        target = [r["words"][0] for r in rows]
        result = outcomes(rows,target,[True]*len(rows),True)
        assert "0" not in result["topic"] and "1" not in result["other"]
        print("Both directions checked")
    else:
        for name in args.names:
            run(name,args.labels,d,world)
