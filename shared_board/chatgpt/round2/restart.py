"""Independent day and night process steps for the one-file candidate."""
import argparse
import sys
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from companion import Companion,Session,Spoken,load
from lessons import WORK,load_json,save_json
from assemble import digest
from overnight import exams,rehearsal,score
from train import setup,clock


def archive(stem,i,day):
    return WORK/f"{stem}_sleep{i}_{day}.pt"


def wake(name,owner,day,c,prefix):
    if day==0:
        net,meta = load(name,c,"cpu",prefix)
        assert not net.slow.any() and digest(net.state_dict())==meta["model_hash"]
    else:
        net = Companion(name[0],c,int(name[1]))
        raw = torch.load(archive(f"{prefix}_{name}",owner,day),map_location="cpu",weights_only=True)
        net.load_state_dict(raw,strict=True)
        assert net.slow.any()
    fresh = net.start(1)
    assert all(not getattr(fresh,k).any() for k in fresh._fields if k not in ("origin","axes"))
    return Session(net.eval(),c)


def ask(agent,questions,live=None):
    s = agent.net.start(len(questions))
    if live is not None:
        s = s._replace(matrix=live.expand(len(questions),-1,-1,-1))
    return agent.live(questions,s)[0]


@torch.inference_mode()
def night(name,day,d,c,prefix):
    stem = f"{prefix}_{name}"
    data = load_json(WORK/"day_inputs.json")
    qs,guard = rehearsal(d)
    rows = []
    start = clock()
    for i in range(4):
        agent = wake(name,i,day-1,c,prefix)
        inputs = data[f"{name[1]}_{i}"][day-1]
        s = None
        for q in inputs:
            _,s,_ = agent.live([q],s)
        questions = exams(d)
        prior,live = ask(agent,questions),ask(agent,questions,s.matrix)
        old = digest({k:v for k,v in agent.net.state_dict().items() if k!="slow"})
        fit = agent.net.sleep(s.matrix,agent.tensor(qs),agent.tensor(guard))
        weights = agent.net.state_dict()
        assert old==digest({k:v for k,v in weights.items() if k!="slow"})
        path = archive(stem,i,day)
        tmp = path.with_suffix(".part")
        torch.save(weights,tmp)
        tmp.replace(path)
        rows.append(dict(turns=len(inputs),prior=prior,live=live,fit=fit,owner=i,checksum=digest(weights)))
    save_json(WORK/f"{stem}_night{day}.json",dict(rows=rows,started=start,ended=clock()))
    print(clock(),stem,"finished night",day,flush=True)


@torch.inference_mode()
def morning(name,day,d,c,prefix):
    import assess
    stem = f"{prefix}_{name}"
    p = load_json(WORK/"panels.json")
    start = clock()
    old = load_json(WORK/f"{stem}_language_result.json")["speech"]["chat"]
    base = {k:old[k] for k in ("M2_paired","T1","bpc","held")}
    base["override"] = load_json(WORK/f"{stem}_memory_result.json")["short"]["held0"]["hits"]
    # Answer with a cold network before loading any past answers or labels.
    states,answers = [],[]
    for i in range(4):
        agent = wake(name,i,day,c,prefix)
        states.append(digest(agent.net.state_dict()))
        answers.append(ask(agent,exams(d)))
    night = load_json(WORK/f"{stem}_night{day}.json")
    labels = load_json(WORK/"day_labels.json")
    records = []
    for i in range(4):
        ctl = night["rows"][i]
        assert ctl["owner"]==i and states[i]==ctl["checksum"]
        gold = labels[f"{name[1]}_{i}"]
        result = dict(owner=i,turns=ctl["turns"],cold=score(d,answers[i],gold,day),
                      live=score(d,ctl["live"],gold,day),prior=score(d,ctl["prior"],gold,day),
                      fit=ctl["fit"],verified=True)
        if day==1:
            agent = wake(name,i,day,c,prefix)
            ordinary = assess.conversation(agent,p,{})
            result["ordinary"] = {k:ordinary[k] for k in ("M2_paired","T1","bpc","held")}
            immediate = p[name[1]]["short"]["held0"]
            result["override"] = assess.short_line(agent,d,immediate,set(p["legacy_value_overlap"]),"held0")["hits"]
        records.append(result)
    out = dict(run=name,started=start,ended=clock(),day=day,baseline=base,owners=records,
               night_start=night["started"],night_end=night["ended"],
               parameters=sum(v.numel() for v in agent.net.parameters()),new_parameters=agent.net.slow.numel())
    save_json(WORK/f"{stem}_day{day}_result.json",out)
    print(clock(),stem,"scored morning",day,flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=["night","morning"])
    ap.add_argument("day",type=int,choices=[1,2])
    ap.add_argument("names",nargs="+")
    ap.add_argument("--prefix",default="I1")
    args = ap.parse_args()
    setup("cpu")
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    for name in args.names:
        (night if args.stage=="night" else morning)(name,args.day,d,c,args.prefix)
