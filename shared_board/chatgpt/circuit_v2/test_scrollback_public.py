"""SCROLLBACK. Reconstruct the registered decisions without any private model."""
from pathlib import Path
from collections import defaultdict
import sys
import re
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from scrollback_totals import virtual,visit,decision,STOPS


def sig(x):
    assert re.fullmatch("[a-f0-9]{64}",x),x


def rows(k):
    return list(table("scrollback",k))


def key(r):
    return r["seed"],r["arm"],r["version"]


def check():
    assert not sys.flags.optimize
    specs=rows("models")
    arms={key(x)for x in specs}
    assert len(specs)==len(arms)==18
    steps=defaultdict(list)
    for x in rows("steps"):
        assert math.isfinite(float(x["norm"]))and math.isfinite(float(x["loss"]))
        steps[key(x)].append(x["step"])
    for x in specs:
        assert x["batch"]==64 and x["updates"]==768 and x["lessons"]==6144
        assert steps[key(x)]==list(range(1,769))
        assert x["n"]==(857 if x["arm"]=="gru"else 885)
        for k in ("training","labels","order","decoder","parent","before","after","panel"):sig(x[k])
        pair=[v for v in specs if key(x)[:2]==key(v)[:2]]
        assert len(pair)==2
        for k in ("before","training","labels","order","decoder","parent","panel","features","shuffle"):
            assert pair[0][k]==pair[1][k]
    probes=defaultdict(list)
    for x in rows("virtual"):
        assert x["passed"]==int(x["output"]==x["goal"]and x["route"])
        assert x["route"]==int(x["wanted"]==x["used"])
        probes[key(x),x["panel"]].append(x)
    assert len(probes)==len(arms)*2
    for s in rows("screen"):
        u=virtual(probes[key(s),s["panel"]])
        assert s==dict(seed=s["seed"],version=s["version"],arm=s["arm"],panel=s["panel"],**u)
    assert len(rows("change"))==18 and len(rows("screen"))==36
    for pair in rows("change"):
        x,y=(probes[(pair["seed"],pair["arm"],a),pair["panel"]]for a in ("base","relative"))
        assert pair["fixed"]==sum(v["passed"]*(1-u["passed"])for u,v in zip(x,y,strict=True))
        assert pair["broken"]==sum(u["passed"]*(1-v["passed"])for u,v in zip(x,y,strict=True))
        assert pair["after"]-pair["before"]==pair["fixed"]-pair["broken"]
        assert pair["before"]==virtual(x)["correct"]and pair["after"]==virtual(y)["correct"]
        assert pair["passed"]==int(pair["after"]>=160 and pair["after"]-pair["before"]>=32 and
          (pair["panel"]!="fresh"or virtual(y)["safe"]>=44))
    replay={}
    for q in rows("receipts"):
        for k in ("method","result","exam"):sig(q[k])
        assert bool(q["restored"])==bool(q["verified"])
        if q["verified"]:sig(q["restored"])
        if q["stage"]=="exam":replay[key(q)]=q["verified"]
    read=defaultdict(list)
    for q in rows("reads"):
        y=[float(q["p%d"%j])for j in range(5)]
        assert abs(sum(y)-1)<1e-5 and q["source"]==y.index(max(y))
        assert q["exact"]==int(q["target"]==q["finger"])and q["chars"]<=224
        read[key(q),q["case"],q["branch"]].append(q)
    trials=defaultdict(list)
    for q in rows("turns"):
        assert q["effect"]==int(any(q[k]for k in ("marks","attempts","applied","submitted")))
        assert q["flips"]==q["older"]+q["next"]
        assert q["branch"]in STOPS
        assert len(read[key(q),q["case"],q["branch"]])==q["reads"]
        if q["branch"]=="closed":assert q["flips"]==0
        if q["flips"]:
            sig(q["browse"])
            sig(q["changed"])
        if q["safe"]:assert q["attempts"]==q["applied"]==q["flips"]+q["presses"]+1
        for k in ("points","actions","target","before","after","clicks","labels"):sig(q[k])
        trials[key(q),q["case"]].append(q)
    outcomes=defaultdict(list)
    ordered=[]
    for x in rows("bases"):
        v=trials[key(x),x["case"]]
        assert len({q["branch"]for q in v})==len(v)
        for q in v:
            assert q["match"]==(0 if x["subject"]<0 else(q["mask"]>>x["subject"])&1)
        values=dict(seed=x["seed"],version=x["version"],arm=x["arm"],case=x["case"],**visit(x,v))
        outcomes[key(x)].append(values)
        ordered.append(values)
    assert ordered==rows("visits")
    summaries={}
    for x in rows("decision"):
        values=decision(outcomes[key(x)])
        assert x==dict(seed=x["seed"],arm=x["arm"],version=x["version"],verified=replay[key(x)],**values)
        summaries[key(x)]=x
    assert len(summaries)==len(outcomes)==len(replay)
    for d in rows("delta"):
        x,y=[summaries[d["seed"],d["arm"],a]for a in ("base","relative")]
        assert d["before"]==x["delayed"]and d["after"]==y["delayed"]
        assert d["verified"]==x["verified"]*y["verified"]
        assert d["gate"]==int(d["verified"]and y["narrow"]and d["after"]-d["before"]>=2)
    print("SCROLLBACK",len(probes)*192,"virtual trials",len(ordered),"visits",sum(replay.values()),"replayed sets")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()
