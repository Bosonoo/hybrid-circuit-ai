"""B1n. The deployed package and its normal sleep transition, with independent controls."""
from pathlib import Path
import argparse
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from candidate_model import Desk,WORK,NAMES
from visit_run import PACKAGE,ROOT
from silent_night import fingerprint,unchanged,fresh,Spoken,ask,digest
from lessons import load_json,save_json,words,Q,W
from train import clock,setup
from overnight import exams,score

PANELS = ("day","N2f","N2Rn","B1new")
SLOW = WORK/"two_nights"
DIM = ("M2_paired","T1","bpc","held")


def prepare():
    d,p = [load_json(WORK/f"{x}.json") for x in ("practice","panels")]
    used = set()
    for panel in PANELS[:-1]:
        values = load_json(WORK/f"{panel}_labels.json")
        used.update(v.lower() for row in values.values() for k in ("first","one","two") for v in row[k].values())
    for seed in "123":
        visits = load_json(ROOT/f"{seed}_key.json")
        used.update(r["texts"][0].split()[-1].rstrip(".").lower() for r in visits)
    fresh(d,p,Spoken(d),9381536,"B1new",used)
    new = load_json(WORK/"B1new_labels.json")
    taken = [v.lower() for row in new.values() for k in ("first","one","two") for v in row[k].values()]
    assert len(set(taken))==180 and not set(taken)&used
    for panel in PANELS:
        data = load_json(WORK/f"{panel}_inputs.json")
        assert len(data)==12
        for q in [q for both in data.values() for day in both for q in day]+exams(d):
            assert q.isascii() and "_" not in q
            assert 0<len(words(q))<=Q and max(map(len,words(q)))<=W
        print(panel,fingerprint(data),"held-out inputs verified")


def path(name,key,i,day):
    if day==0:
        return PACKAGE/f"{name}.pt"
    return SLOW/f"{key}_{name}_{i}_night{day}.pt"


def night(name,key,day,d):
    inputs = load_json(WORK/f"{key}_inputs.json")
    rows,started = [],clock()
    for i in range(4):
        desk = Desk.open(path(name,key,i,day-1))
        net = desk.network.net
        frozen = unchanged(net)
        first = digest(net.state_dict())
        original = desk.id
        prompts = inputs[f"{name[1]}_{i}"][day-1]
        for line in prompts:
            desk.hear(line)
        # These two observations use independent branches, never the
        # live state. One receives a copy of the two fast connections.
        prior = ask(desk.network,exams(d))
        live = ask(desk.network,exams(d),desk.state.matrix.clone())
        assert first==digest(net.state_dict())
        fit = desk.sleep_into(path(name,key,i,day))
        assert frozen==unchanged(net) and desk.id!=original
        assert fit["sums"]==12288 and not desk.state.gram.any()
        rows.append(dict(owner=i,inputs=fingerprint(prompts),turns=len(prompts),
                         fit=fit,prior=prior,live=live,frozen=frozen[:32],start=original[:32],
                         final=desk.id[:32],model_parent=first,model_hash=digest(net.state_dict())))
    save_json(SLOW/f"{key}_{name}_night{day}.json",dict(started=started,ended=clock(),rows=rows))
    print(clock(),name,key,"night",day,flush=True)


def morning(name,key,day,d,source):
    import assess
    begun = clock()
    panel = load_json(WORK/"panels.json")
    speech = load_json(WORK/f"{source}_{name}_language_result.json")
    mem = load_json(WORK/f"{source}_{name}_memory_result.json")
    assert speech["meta"]==mem["meta"]
    base = {k:speech["speech"]["chat"][k] for k in DIM}
    base["override"] = mem["short"]["held0"]["hits"]
    # Do every cold-start probe before reading any answers or night log.
    rows = []
    for i in range(4):
        desk = Desk.open(path(name,key,i,day))
        agent = desk.network
        assert not desk.state.matrix.any() and not desk.state.gram.any() and not desk.state.coactivity.any()
        record = dict(replies=ask(agent,exams(d)),model_hash=digest(agent.net.state_dict()),
                      frozen=unchanged(agent.net)[:32],final=desk.id[:32])
        if day==1:
            analysis = assess.conversation(agent,panel,{})
            record["ordinary"] = {k:analysis[k] for k in DIM}
            check = panel[name[1]]["short"]["held0"]
            record["override"] = assess.short_line(agent,d,check,set(panel["legacy_value_overlap"]),"held0")["hits"]
        assert record["model_hash"]==digest(agent.net.state_dict())
        rows.append(record)
    controls = load_json(SLOW/f"{key}_{name}_night{day}.json")
    labels = load_json(WORK/f"{key}_labels.json")
    out = []
    for i,(row,before) in enumerate(zip(rows,controls["rows"])):
        assert i==before["owner"]
        assert all(row[k]==before[k] for k in ("model_hash","frozen","final"))
        gold = labels[f"{name[1]}_{i}"]
        x = {k:v for k,v in before.items() if k not in ("prior","live")}
        for key0,values in (("cold",row["replies"]),("prior",before["prior"]),("live",before["live"])):
            x[key0] = score(d,values,gold,day)
            x[key0+"_replies"] = fingerprint(values)
        if day==1:
            x.update(ordinary=row["ordinary"],override=row["override"])
        else:
            x["previous"] = score(d,before["prior"],gold,1)
        out.append(x)
    data = dict(run=name,owners=out,started=begun,ended=clock(),day=day,panel=key,baseline=base,
                night_start=controls["started"],night_end=controls["ended"],source=source)
    save_json(WORK/f"B1n_{key}_{name}_day{day}_result.json",data)
    print(clock(),name,key,"morning",day,flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=["prepare","night","morning"])
    ap.add_argument("day",type=int,nargs="?",choices=[1,2])
    ap.add_argument("names",nargs="*")
    ap.add_argument("--source",default="J2")
    args = ap.parse_args()
    setup("cpu")
    if args.stage=="prepare":
        prepare()
    else:
        assert args.names and args.day and args.source in ("J2","J2R")
        with torch.inference_mode():
            for name in args.names:
                assert name in NAMES
                d = load_json(WORK/"practice.json")
                for key in PANELS:
                    if args.stage=="night":
                        night(name,key,args.day,d)
                    else:
                        morning(name,key,args.day,d,args.source)
