"""Verify retained fits and both fresh replays before reporting WORDMARK."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import wordmark_cases as c
import wordmark_totals as s
import twoends_scores as earlier
from twoends_scores import read,digest,HERE,ROOT


def permission():
    marks=[]
    for i in (1,2,3):
        d=defaultdict(list)
        earlier.study(d,i)
        p,=[z for z in d["changes"]if z["panel"]=="passive"]
        marks.append([i,p["gain"],d["decision"][0]["transfers"],c.stamp(d["records"])])
    assert all(y>=40 and z<48 for _,y,z,_ in marks)
    return marks


def treatment(data,i,arm,passed,lesson):
    k=dict(seed=i,mode=arm)
    folder=ROOT/f"v2wordmark{i}"/arm
    a,b=[read(folder/n)for n in ("exam.json","replay.json")]
    z=a["proof"]
    assert z==b["proof"]
    info=z["config"]
    assert (i,arm,3,c.STEPS)==(info["seed"],info["arm"],info["teacher"],info["steps"])
    assert info["scripts"]=={s:digest(HERE/(s+".py"))for s in
        ("wordmark_cell","wordmark_cases","wordmark_run","twoendsr_cases","twoendsr_cell","twoends_run","twoends_cell","twoends_cases")}
    home=ROOT/f"v2caesura{i}"/("gru"if arm=="gru"else "both")
    assert info["replayed"]==digest(home/"replay.json")and info["original"]==read(home/"replay.json")["proof"]["model"]
    fit_hash=pre_hash=weight=""
    epoch_time=0.
    if arm in c.ARMS:
        pre,fit=[read(folder/n)for n in ("pre.json","fit.json")]
        epoch_time=pre["elapsed"]+fit["elapsed"]
        u,v=pre["proof"],fit["proof"]
        setup=u["setup"]
        assert setup==v["setup"]and setup["config"]==info and setup["passage"]==passed
        assert setup["checked"]["matched"] and setup["checked"]["blind"] and setup["checked"]["labels"]
        assert setup["training"]["deck"]==lesson and setup["training"]["sequences"]==16384
        assert digest(folder/"point100.pt")==u["checkpoint"]
        assert len(u["trace"])==110 and len(v["trace"])==924
        assert u["trace"][100:]==v["trace"][:10] and u["restart"]==v["restart"]
        pre_hash=digest(folder/"pre.json")
        assert pre_hash==v["origin"]
        assert z["fit"]==digest(folder/"fit.json")
        assert info["start"]!=z["model"]==v["trained"]
        assert digest(folder/"model.pt")==v["weight"]
        assert info["trainable"]==(info["params"]if arm=="gru"else 386)
        for leg,h in enumerate((u["trace"],v["trace"])):
            for j,(loss,norm,actor,tool,signal)in enumerate(h):
                assert math.isfinite(loss)and math.isfinite(norm)and 0<=min(actor,tool,signal)<=max(actor,tool,signal)<=16
                data["steps"].append(dict(**k,leg=leg,step=leg*100+1+j,loss=loss,norm=norm,
                                                 job=actor,tool=tool,effect=signal))
        fit_hash=v["restart"]
        weight=v["weight"]
    else:
        ref=ROOT/f"v2twoends{i}"/arm/"replay.json"
        assert z["fit"]==digest(ref)and info["start"]==z["model"]==info["original"]
        original=read(ref)["proof"]
    assert set(z["held"])==set(z["records"])==set(c.ALL)
    assert set(z["exchanged"])==(s.SWAPS if arm in s.LEARN else set())
    worst=0.
    for p in c.ALL:
        assert z["held"][p]["deck"]==c.stamp(list(c.held(p)))
        records=z["records"][p]
        if arm in c.BASE and p in c.old.ALL:assert records==original["records"][p]
        for j in range(24):
            r=records[str(j)]
            assert set(r["reads"])==set(s.t.modes(arm))|({"sham"}if arm!="gru"else set())
            code=s.t.compress(r)
            alt=flip=""
            size=0.
            if p in z["exchanged"]:
                w=z["exchanged"][p][str(j)]
                assert w["identity"]==c.stamp(r["reads"]["ordinary"])
                alt=s.t.encode(w["choice"])
                alt=alt["choices"]+alt["ties"]
                size=w["gain"]
                assert 0<=size<=2
                flip=c.stamp(w)
            worst=max(worst,r["delta"])
            data["records"].append(dict(**k,panel=p,j=j,answers=code,alternative=alt,exchanged=flip,gain=size,
                                        proof=c.stamp(r),delta=r["delta"]))
    data["runs"].append(dict(**k,params=info["params"],trainable=info["trainable"],state=info["state"],
        initial=info["start"],parent=info["original"],model=z["model"],maxdiff=worst,training=epoch_time,
        seconds=a["elapsed"],again=b["elapsed"],scripts=c.stamp(info["scripts"]),decks=c.stamp(z["held"]),
        course=lesson,setup=c.stamp(info),condition=c.stamp(passed),pre=pre_hash,restart=fit_hash,weight=weight,
        finish=z["fit"],exam=digest(folder/"exam.json"),replay=digest(folder/"replay.json")))


def study(data,i,approval):
    practice=c.stamp(list(c.teaching(i)))
    for arm in s.STUDY:treatment(data,i,arm,approval,practice)
    s.assemble(data,i)


def emit():
    data=defaultdict(list)
    approval=None
    for i in (1,2,3):
        if all((ROOT/f"v2wordmark{i}"/arm/"replay.json").is_file()for arm in s.STUDY):
            if approval is None:approval=permission()
            study(data,i,approval)
    for k,v in data.items():
        for j in range(0,len(v),900):
            report.output(f"wordmark_{k}_{j//900+1:02d}.csv",v[j:j+900])
    print("WORDMARK",{k:len(v)for k,v in data.items()})


if __name__=="__main__":emit()
