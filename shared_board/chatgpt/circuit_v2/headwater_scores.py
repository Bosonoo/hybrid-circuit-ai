"""HEADWATER. Only public numbers and digests. No story text or reusable state."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import knotwork_cases as alphabet
import headwater_cases as tasks
from secondpostr_scores import get,file,level
from test_headwater_public import totals,PLANS,TESTS,FITS


def collect():
    assert (PLANS,FITS,TESTS)==(tasks.PANEL,tasks.FITS,tasks.TESTS)
    t=defaultdict(list)
    base=report.DATA
    for i in (1,2,3):
        p=Path(f"v2headwater{i}")
        folder=Path(f"v2secondpostr{i}")
        if not(base/p/"settings.json").is_file():continue
        s,stamp=get(p/"settings.json")
        old,key=get(folder/"settings.json")
        assert s["seed"]==i and s["bank"]==old["bank"] and key==s["original"]
        assert s["timing"]==old["schedule"]==tasks.SIGN(list(tasks.orders(i)))
        assert s["method"].items()>=old["method"].items()
        assert all(v==file(Path(__file__).with_name(k+".py"))for k,v in s["method"].items())
        train=tasks.c.course(i)["mixed"]
        assert tasks.SIGN(train)==s["train"]==old["training_mixed"]
        deck=tasks.verify(train,tasks.c.deck())
        assert s["data"]==tasks.SIGN(deck)
        vocab=sorted({w for z in train for line in z["messages"]+z["questions"]
                         for sent in tasks.clauses(line)for w in sent})
        assert tasks.SIGN(vocab)==s["lex"]
        _,terms,ids=alphabet.contacts(base.resolve(),i)
        dec={tuple(row):k for k,row in enumerate(ids)}
        assert len(dec)==131 and old["lex"]==tasks.SIGN(terms)
        t["settings"].append(dict(s,method=tasks.SIGN(s["method"]),receipt=stamp))
        for a in FITS:
            if not(base/p/(a+".json")).exists():continue
            x,k=get(p/(a+".json"))
            assert x["cfg"]==stamp and x["weights"]==file(base/p/(a+".npz"))
            assert x["kind"]==a and x["seed"]==i
            notes=x.pop("steps")
            t["fits"].append(dict(**x,receipt=k))
            for j,(step,order)in enumerate(zip(notes,tasks.orders(i),strict=True),1):
                assert step["k"]==j and step["batch"]==tasks.SIGN(order)[:20]
                t["updates"].append(dict(seed=i,kind=a,**step))
        for a in TESTS:
            if not(base/p/(a+"_replay.json")).is_file():continue
            info,k=get(p/(a+"_exam.json"))
            rev,k2=get(p/(a+"_replay.json"))
            proof=info["proof"]
            assert rev["exam"]==k and rev["proof"]==tasks.SIGN(proof)
            assert proof["seed"]==i and proof["arm"]==a and proof["cfg"]==stamp
            if a in TESTS[:3]:
                prior,sha=get(folder/(a+"_exam.json"))
                replay,seal=get(folder/(a+"_replay.json"))
                assert prior["proof"]["outputs"]==proof["out"][:2304]
                assert proof["model"]==prior["proof"]["model"]and proof["previous"]==sha==replay["exam"]
                assert tasks.SIGN(prior["proof"])==replay["signature"]
            else:
                assert proof["previous"]=="none"
                assert proof["model"]==get(p/(("slope"if a=="flip"else a)+".json"))[1]
            assert len(proof["review"])==144
            t["tests"].append(dict(seed=i,arm=a,cfg=stamp,exam=k,replay=k2,proof=rev["proof"],
                    model=proof["model"],prior=proof["previous"],states=tasks.SIGN(proof["review"]),
                    seconds=info["seconds"],again=rev["seconds"]))
            for j,(z,y)in enumerate(zip(deck,proof["out"],strict=True)):
                truth={q+r:terms.index(w) for q,row in (("want",z["target"]),
                       ("other",z["initial" if not z["role"] else "revised"]))
                       for r,w in zip(tasks.c.KIND,row,strict=True)}
                predicted={r:-2 if b else dec.get(tuple(x),-1)for r,x,b in zip(tasks.c.KIND,y["words"],y["ties"],strict=True)}
                assert len(y["g"])==len(z["messages"]) and len(y["q"])==3
                t["items"].append(dict(seed=i,arm=a,panel=z["panel"],j=j,role=z["role"],pair=z["p"],
                      opening=level(y["g"][0]),change=level(y["g"][1]),
                      side=level(max(y["g"][2:],default=0.)),read=level(sum(y["q"])/3),
                      answers=tasks.SIGN(y)[:24],**truth,**predicted))
    totals(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for z in range(0,len(rows),1800):
            report.output("headwater_%s_%03d.csv"%(k,z//1800+1),rows[z:z+1800])
    print("HEADWATER",len(t["fits"]),len(t["tests"]),t["decision"])


if __name__=="__main__":emit()
