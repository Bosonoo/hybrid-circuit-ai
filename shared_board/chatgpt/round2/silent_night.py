"""N2. Learn overnight from internal connections with no rehearsal prompts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from lessons import WORK,Q,load_json,save_json,words
from train import clock,setup
from companion import Companion,Session,Spoken
from restart import archive,wake as first,ask
from assemble import digest
from overnight import exams,score
from refer_panels import coin

RANK = 6
BOTH = ("N2","N2f")


def fingerprint(s):
    return hashlib.blake2b(json.dumps(s,sort_keys=True).encode(),digest_size=16).hexdigest()


def fresh(d,p,c,seed_value=331930,tag="N2f",excluded=()):
    seen = set(c.inp)|{w.lower() for w in c.pool}|{w.lower() for w in d["novel"]}
    seen.update(w.lower() for group in d["values"] for w in group)
    seen.update(x.lower() for x in excluded)
    labels,inputs = {},{}
    rng = np.random.default_rng(seed_value)
    def invented():
        while True:
            x = coin(rng)
            if x not in seen:
                seen.add(x)
                return x.capitalize()
    def say(i,v,edit=False):
        t = d["slots"][i]["tell"][int(rng.integers(2))].format(v=v)
        if edit:
            t = ("Actually, ","No, ")[int(rng.integers(2))]+t[0].lower()+t[1:]
        return t
    for seed in "123":
        other = [row["q"] for row in p["test"] if row["set"]=="new pairing"]
        for owner in range(4):
            sample = f"{seed}_{owner}"
            order = rng.permutation(8).tolist()
            corrected = rng.choice(8,3,replace=False).tolist()
            changed = rng.choice(8,4,replace=False).tolist()
            kept = sorted(set(range(8))-set(changed))
            init = {str(i):invented() for i in range(8)}
            a = {**init,**{str(i):invented() for i in corrected}}
            b = {**a,**{str(i):invented() for i in changed}}
            u = [say(i,init[str(i)]) for i in order]+[say(i,a[str(i)],True) for i in corrected]
            v = [say(i,b[str(i)],True) for i in changed]
            for seq,n in ((u,3),(v,2)):
                for _ in range(n):
                    seq.insert(int(rng.integers(len(seq)+1)),str(rng.choice(other)))
                assert all(0<len(words(x))<=Q for x in seq)
            for k,z in ((init,u),(a,u),(b,u+v)):
                assert all(x in words(" ".join(z)) for x in k.values())
            labels[sample] = dict(first=init,one=a,two=b,correct=corrected,changed=changed,kept=kept)
            inputs[sample] = [u,v]
    assert len(inputs)==len(labels)==12
    save_json(WORK/f"{tag}_inputs.json",inputs)
    save_json(WORK/f"{tag}_labels.json",labels)
    print("Fresh synthetic days",fingerprint(inputs))


@torch.no_grad()
def change(fast):
    # Only the two live projections enter, no word prompts or user text.
    assert len(fast)==1 and fast.ndim==4
    m = fast.squeeze(0).double()
    top = torch.linalg.svd(m,full_matrices=False)[0][:,:,:RANK]
    fit = top@(top.transpose(1,2)@m)
    dw = torch.cat((fit,-fit),dim=1)
    return dw.to(fast.dtype),fit


@torch.no_grad()
def consolidate(net,fast):
    before = net.slow.clone()
    increment,approx = change(fast)
    net.slow.add_(increment)
    # Rank in the actual stored difference, ignoring relative float32
    # round-off below 1e-5. rank of the ideal update is <=6 by construction.
    diff = net.slow.double()-before.double()
    rank = torch.linalg.matrix_rank(diff,rtol=1e-5)
    assert (rank<=RANK).all() and net.slow.isfinite().all()
    m = fast[0].double()
    total = m.square().sum((1,2))
    err = ((m-approx).square().sum((1,2))/total.clamp_min(1e-20)).sqrt()
    return dict(rank=rank.tolist(),relative=err.tolist(),energy=(1.-err.square()).tolist(),
                norm=total.sqrt().tolist())


def start(name,i,day,c,tag):
    if not day:
        return first(name,i,day,c,"I1R")
    net = Companion(name[0],c,int(name[1]))
    weights = torch.load(archive(f"{tag}_{name}",i,day),map_location="cpu",weights_only=True)
    net.load_state_dict(weights,strict=True)
    assert net.slow.any()
    return Session(net.eval(),c)


def unchanged(net):
    return digest({k:v for k,v in net.state_dict().items() if k!="slow"})


def prefix(tag):
    if tag.startswith(("N2R","N2X")):
        return {"f":"N2f","n":"N2Rn"}.get(tag[-1],"day")
    return "day" if tag=="N2" else "N2f"


@torch.inference_mode()
def night(name,day,d,c,tag):
    stem = f"{tag}_{name}"
    data = load_json(WORK/f"{prefix(tag)}_inputs.json")
    rows,stamp = [],clock()
    for i in range(4):
        agent = start(name,i,day-1,c,tag)
        orig = digest(agent.net.state_dict())
        frozen = unchanged(agent.net)
        prompts = data[f"{name[1]}_{i}"][day-1]
        s = None
        for text in prompts:
            _,s,_ = agent.live([text],s)
        # Two independent controls, evaluated from the incoming weights.
        # No write to s. These answers and questions stay out of change().
        prior = ask(agent,exams(d))
        live = ask(agent,exams(d),s.matrix)
        assert orig==digest(agent.net.state_dict())
        fit = consolidate(agent.net,s.matrix)
        assert frozen==unchanged(agent.net)
        weights = agent.net.state_dict()
        path = archive(stem,i,day)
        tmp = path.with_suffix(".part")
        torch.save(weights,tmp)
        tmp.replace(path)
        rows.append(dict(owner=i,inputs=fingerprint(prompts),turns=len(prompts),fit=fit,prior=prior,
                         live=live,model_parent=orig,model_hash=digest(weights),frozen=frozen[:32]))
    save_json(WORK/f"{stem}_night{day}.json",dict(rows=rows,started=stamp,ended=clock()))
    print(clock(),stem,"night",day,flush=True)


@torch.inference_mode()
def morning(name,day,d,c,tag):
    import assess
    stem = f"{tag}_{name}"
    stamp = clock()
    ch = load_json(WORK/f"I1R_{name}_language_result.json")["speech"]["chat"]
    base = {k:ch[k] for k in ("M2_paired","T1","bpc","held")}
    base["override"] = load_json(WORK/f"I1R_{name}_memory_result.json")["short"]["held0"]["hits"]
    replies,actual = [],[]
    for i in range(4):
        agent = start(name,i,day,c,tag)
        actual.append((digest(agent.net.state_dict()),unchanged(agent.net)[:32]))
        replies.append(ask(agent,exams(d)))
    keys = load_json(WORK/f"{prefix(tag)}_labels.json")
    p = load_json(WORK/"panels.json")
    controls = load_json(WORK/f"{stem}_night{day}.json")
    records = []
    for i,(ctl,reply) in enumerate(zip(controls["rows"],replies)):
        assert (ctl["model_hash"],ctl["frozen"])==actual[i] and i==ctl["owner"]
        gold = keys[f"{name[1]}_{i}"]
        x = {k:v for k,v in ctl.items() if k not in ("live","prior")}
        for k,value in (("cold",reply),("prior",ctl["prior"]),("live",ctl["live"])):
            x[k] = score(d,value,gold,day)
        if day==1:
            agent = start(name,i,day,c,tag)
            ordinary = assess.conversation(agent,p,{})
            x["ordinary"] = {k:ordinary[k] for k in ("M2_paired","T1","bpc","held")}
            immediate = p[name[1]]["short"]["held0"]
            x["override"] = assess.short_line(agent,d,immediate,set(p["legacy_value_overlap"]),"held0")["hits"]
        else:
            x["previous"] = score(d,ctl["prior"],gold,1)
        x["verified"] = True
        records.append(x)
    row = dict(run=name,day=day,baseline=base,owners=records,started=stamp,ended=clock(),
               night_start=controls["started"],night_end=controls["ended"],source="I1R")
    save_json(WORK/f"{stem}_day{day}_result.json",row)
    print(clock(),stem,"morning",day,flush=True)


def check(d,c):
    fresh(d,load_json(WORK/"panels.json"),c)
    torch.manual_seed(4181)
    for n in (1,5,6,7,32):
        x = torch.randn(1,2,32,n)@torch.randn(1,2,n,1089)
        delta,fit = change(x)
        assert delta.shape==(2,64,1089)
        assert torch.equal(delta[:,:32],-delta[:,32:])
        assert (torch.linalg.matrix_rank(delta,rtol=1e-5)<=min(n,RANK)).all()
        rem = (x[0].double()-fit).square().sum((1,2))
        optimum = torch.linalg.svdvals(x[0].double())[:,RANK:].square().sum(1)
        torch.testing.assert_close(rem,optimum,atol=1e-7,rtol=1e-7)
    print("Rank, sign, residual and independent sample checked")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=["night","morning","check"])
    ap.add_argument("day",type=int,nargs="?",choices=[1,2])
    ap.add_argument("names",nargs="*")
    args = ap.parse_args()
    setup("cpu")
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    if args.stage=="check":
        check(d,c)
    else:
        assert args.names and args.day
        for name in args.names:
            for tag in BOTH:
                (night if args.stage=="night" else morning)(name,args.day,d,c,tag)
