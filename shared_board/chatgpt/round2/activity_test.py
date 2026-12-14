"""N2R. Independent sleep experiments with the same user inputs."""
import argparse
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from silent_night import (WORK,load_json,save_json,setup,clock,fresh,fingerprint,Spoken,
                          start,unchanged,ask,exams,digest,RANK,prefix,archive,morning,change,score)
from activity import accumulate,begin,advance,learn,adjustment
from consolidate import basis
from overnight import rehearsal

REGULAR = ("N2R","N2Xa")
CONTROL = ("N2Xg","N2Xh","N2Xs")
SUFFIX = ("","f","n")


def store(net,stem,i,day):
    path = archive(stem,i,day)
    tmp = path.with_suffix(".part")
    state = net.state_dict()
    torch.save(state,tmp)
    tmp.replace(path)
    return digest(state)


def update(agent,s,rule,d):
    # Only the two N1 comparisons below use the guided questions.
    if rule in REGULAR:
        return learn(agent.net.slow,s,RANK if rule=="N2R" else None)
    fast = s.body.matrix
    if rule=="N2Xs":
        agent.net.slow.add_(torch.cat((fast[0],-fast[0]),1))
        return dict(signed=True)
    qs,other = rehearsal(d)
    if rule=="N2Xh":
        fast = change(fast)[1][None].to(fast.dtype)
    return agent.net.sleep(fast,agent.tensor(qs),agent.tensor(other))


@torch.inference_mode()
def night(name,day,d,c,suffix,methods):
    tags = [m+suffix for m in methods]
    data = load_json(WORK/f"{prefix(tags[0])}_inputs.json")
    records = {tag:[] for tag in tags}
    stamp = clock()
    for i in range(4):
        prompts = data[f"{name[1]}_{i}"][day-1]
        for idx,(method,tag) in enumerate(zip(methods,tags)):
            stem = f"{tag}_{name}"
            if day>1 or idx==0:
                agent = start(name,i,day-1,c,tag)
                orig = digest(agent.net.state_dict())
                frozen = unchanged(agent.net)
                s = begin(agent.net)
                for text in prompts:
                    _,s = advance(agent,text,s)
                prior = ask(agent,exams(d))
                live = ask(agent,exams(d),s.body.matrix)
                previous = agent.net.slow.clone()
            # Day one uses copies of the identical incoming weights and
            # internal activity. All controls diverge only at sleep.
            agent.net.slow.copy_(previous)
            assert digest(agent.net.state_dict())==orig
            fit = update(agent,s,method,d)
            assert unchanged(agent.net)==frozen
            check = store(agent.net,stem,i,day)
            records[tag].append(dict(owner=i,inputs=fingerprint(prompts),turns=len(prompts),fit=fit,prior=prior,
                                     live=live,model_parent=orig,model_hash=check,frozen=frozen[:32]))
    for tag in tags:
        save_json(WORK/f"{tag}_{name}_night{day}.json",dict(rows=records[tag],started=stamp,ended=clock()))
    print(clock(),name,",".join(tags),"night",day,flush=True)


@torch.inference_mode()
def short(name,d,c,tag):
    stamp = clock()
    stem = f"{tag}_{name}"
    actual,replies = [],[]
    for i in range(4):
        model = start(name,i,1,c,tag)
        actual.append((digest(model.net.state_dict()),unchanged(model.net)[:32]))
        replies.append(ask(model,exams(d)))
    keys = load_json(WORK/f"{prefix(tag)}_labels.json")
    controls = load_json(WORK/f"{stem}_night1.json")
    records = []
    for i,(ctl,reply) in enumerate(zip(controls["rows"],replies)):
        assert (ctl["model_hash"],ctl["frozen"])==actual[i] and i==ctl["owner"]
        x = {k:v for k,v in ctl.items() if k not in ("live","prior")}
        for k,pred in (("cold",reply),("prior",ctl["prior"]),("live",ctl["live"])):
            x[k] = score(d,pred,keys[f"{name[1]}_{i}"],1)
        x["verified"] = True
        records.append(x)
    save_json(WORK/f"{stem}_day1_result.json",dict(run=name,day=1,owners=records,started=stamp,ended=clock(),
                                                   night_start=controls["started"],night_end=controls["ended"]))
    print(clock(),stem,"cold control",flush=True)


def checks(d,c):
    # Check against a day-long materialization solely on random matrices.
    torch.manual_seed(734291)
    I = torch.eye(64,dtype=torch.float64)
    for length in (6,14,60):
        k = torch.nn.functional.normalize(torch.randn(2,length,32,dtype=torch.float64),dim=-1)
        w = torch.rand(2,length,1,dtype=torch.float64)
        m = torch.randn(2,32,1089,dtype=torch.float64)
        a,b = torch.zeros(2,64,64,dtype=k.dtype),torch.zeros(2,64,32,dtype=k.dtype)
        for i in range(length):
            a,b = accumulate(k[:,i:i+1],w[:,i:i+1],a,b)
        x = basis(k)
        torch.testing.assert_close(a,x.mT@((w+.01)*x))
        torch.testing.assert_close(b,x.mT@((w+.01)*k))
        full,_ = adjustment(a,b,m,None)
        expect = torch.linalg.solve(a+.02*I,x.mT@((w+.01)*(k@m)))
        torch.testing.assert_close(full,expect,atol=1e-9,rtol=1e-9)
        low,_ = adjustment(a,b,m,RANK)
        assert (torch.linalg.matrix_rank(low)<=RANK).all()
        L = torch.linalg.cholesky(a+.02*I)
        def loss(y):
            return ((w+.01)*(x@y-k@m).square()).sum((1,2))+.02*y.square().sum((1,2))
        optimum = torch.linalg.svdvals(L.mT@full)[:,RANK:].square().sum(1)
        torch.testing.assert_close(loss(low)-loss(full),optimum,atol=1e-8,rtol=1e-8)
        assert a.numel()+b.numel()==12288
    previous = load_json(WORK/"N2f_labels.json")
    used = {s for owner in previous.values() for k in ("first","one","two") for s in owner[k].values()}
    fresh(d,load_json(WORK/"panels.json"),c,331938,"N2Rn",used)
    print("Covariance, ridge, rank, optimal residual and fresh owners checked.")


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
        checks(d,c)
    else:
        assert args.day and args.names
        for name in args.names:
            for end in SUFFIX:
                extra = CONTROL if args.day==1 and end!="n" else ()
                if args.stage=="night":
                    night(name,args.day,d,c,end,REGULAR+extra)
                else:
                    for method in REGULAR:
                        morning(name,args.day,d,c,method+end)
                    for method in extra:
                        short(name,d,c,method+end)
