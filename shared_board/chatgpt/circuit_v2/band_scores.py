"""Recount exact sentences, matched changed judgements and the published promotion test."""
from collections import Counter
import hashlib
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def qualify(s):
    return (s["prior"]==20 and s["swatch"]==s["exchange"]==100 and s["erase_loss"]>=20
            and s["continuous"]>=540 and s["near"]>=960 and s["lift"]>=60 and s["replay"])


def gap(d):
    return "darker" if d<-.05 else "lighter" if d>.05 else "about"


def compare(d):
    rows=d["examples"]
    assert len(rows)==1200
    table=Counter()
    correct=before=acquired=lost=0
    by=Counter()
    for j,r in enumerate(rows):
        y=r["target"]
        kind=gap(r["change"])
        assert r["j"]==j and abs(abs(r["change"])-.05)<=.020001 and kind in y.lower()
        label=y.split(" Use ")[-1]
        table[(kind,label)]+=1
        new=y==r["trial"]
        prior=y==r["reference"]
        correct+=new
        before+=prior
        acquired+=new and not prior
        lost+=prior and not new
        by[kind]+=new
    assert len(table)==30 and set(table.values())=={40}
    assert d["trial"]==correct and d["previous"]==before and acquired-lost==correct-before
    return dict(near=correct,baseline=before,lift=correct-before,gained=acquired,lost=lost,
                **{"near_"+k:by[k] for k in ("darker","about","lighter")})


def test_scores(doc):
    summary={}
    for label,n in (("prior",20),("swatch",100),("continuous",600),("erase",100),("exchange",100)):
        batch=[q for q in doc["examples"] if q["group"]==label]
        assert [q["i"] for q in batch]==list(range(n))
        s=doc["scores"][label]
        assert n==s["n"]
        key="switched" if label=="exchange" else "goal"
        val=sum(q["issued"]==q[key] for q in batch)
        assert val==s["exchanged" if label=="exchange" else "correct"]
        summary[label]=val
    summary["erase_loss"]=summary["swatch"]-summary["erase"]
    return summary


def audit(path,tag):
    d=report.read(path.relative_to(report.DATA))
    seed=d["seed"]
    method=d["method"]
    run=path.parent.name
    assert seed in (1,2,3) and method in ("inherit","gru") and run==f"v2{tag}{method}{seed}"
    assert d["first"]==1 and d["steps"]==d["last"]==1000
    assert not (d["os_input"] or d["usd"] or d["config"]["visual"])
    assert hashlib.sha256((report.DATA/d["checkpoint"]).read_bytes()).hexdigest()==d["sha256"]
    ref=report.read(Path(d["reference"]).parent/"comparison.json")
    assert d["near"]["baseline"]==ref["scores"]
    assert ref["practice"]==d["training_hash"] and d["original"]==ref["sha256"]
    assert 0<=d["near"]["prior_overlap"]<=600
    ref_scores=test_scores(ref)
    which="receipt" if run=="v2bandinherit3" else "verify"
    replay=Path(run+which)/"replay.json"
    ok=False
    if (report.DATA/replay).is_file():
        q=report.read(replay)
        for k in ("practice","seed","method","digest"):
            assert q[k]==d[k]
        assert q["first"]==101 and q["last"]==110 and q["steps"]==10
        assert q["replay_target"]==run+"/u000110.pt"
        ok=q["delta"]==0 and q["identical"]
    near=d["near"]
    out=dict(method=method,seed=seed,trial=tag,parameters=d["parameters"],sha256=d["sha256"],
        practice=d["practice"],challenge=near["token"],replacements=near["replaced"],
        earlier_overlap=near["prior_overlap"],steps=d["steps"],seconds=d["seconds"],replay=ok,
        **{"reference_"+k:v for k,v in ref_scores.items()},**test_scores(d),**compare(near))
    if tag=="axis":
        assert len(d["axis"])==3 and min(d["axis"])>=0 and math.isclose(sum(d["axis"]),1.,abs_tol=2.e-7)
        out.update(zip(("red","green","blue"),d["axis"],strict=True))
        assert d["parameters"]==ref["parameters"]+3
    else:
        assert d["parameters"]==ref["parameters"]
        if run=="v2bandinherit3":
            assert d["confirmed"]==0.
    out["registered"]=qualify(out)
    out["pending_fresh"]=True
    out["passed"]=False
    extra=Path("v2bandfresh"+str(seed))/"fresh.json"
    if (report.DATA/extra).exists():
        x=report.read(extra)
        assert x["near"]==near["token"] and x["seed"]==seed and x["origin"]==23780189+seed
        assert not x["overlap"] and len(set(map(tuple,x["prior"])))==len(x["targets"])==600
        assert x["contamination"]["union"][0]==near["prior_overlap"]
        assert not (x["usd"] or x["updates"] or x["os_input"])
        by={(r["kind"],r["method"]):r for r in x["results"]}
        assert len(by)==len(x["results"])==6
        for k,original in ((tag,d),("compare",ref)):
            z=by[k,method]
            assert z["previous"]==original["scores"]["continuous"]["correct"] and z["sha256"]==original["sha256"]
            assert z["score"]==sum(y==p for y,p in zip(x["targets"],z["said"],strict=True))
        out.update(pending_fresh=False,fresh=by[tag,method]["score"],reference_fresh=by["compare",method]["score"],
                   repeated_offer=x["contamination"]["union"][1],identical=x["contamination"]["union"][2],
                   novel_token=x["token"],passed=out["registered"] and by[tag,method]["score"]>=540)
    return out


def emit():
    rows=[]
    examples=[]
    proof={}
    for tag in ("band","axis"):
        for p in sorted(report.DATA.glob("v2"+tag+"*/"+tag+".json")):
            score=audit(p,tag)
            seed=score["seed"]
            pair=score["practice"],score["challenge"]
            assert proof.setdefault(seed,pair)==pair
            rows.append(score)
            d=report.read(p.relative_to(report.DATA))
            for row in d["examples"]:
                if row["group"]=="swatch" and row["goal"]!=row["issued"]:
                    examples.append(dict(trial=tag,method=d["method"],seed=seed,**row))
    if rows:
        report.output("band.csv",rows)
        report.output("band_swatch_errors.csv",examples)


if __name__=="__main__":
    emit()
