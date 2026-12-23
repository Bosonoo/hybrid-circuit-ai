"""Numerical TITLEPAGE decisions with independent links to unassisted stories."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import titlepage_run as run
import titlepage_totals as totals
import chapbook_scores as author
from chapbook_train import w

BASE=report.DATA.resolve()


def load(p):return report.read(p.relative_to(BASE))


def translate(t,i,a,data,actual,expected):
    # The run stripped piece IDs before saving. Recreate them exclusively
    # from the frozen cases, checking the two-piece digest and full prefix.
    for z,reference in zip(data["rows"],expected,strict=True):
        assert all(z[k]==v for k,v in reference.items()if k not in ("correct","other","previous"))
        assert z["key"]==w.stamp([reference["correct"],reference["other"]])
        f,j,d,kind=[z[k]for k in ("form","j","d","kind")]
        match=actual[i,a,f,j,d]
        assert z["person"]==match["expect"] and z["tool"]==match["required"]
        assert z["held"]==1-match["seen"]
        link=dict(seed=i,arm=a,form=f,j=j,d=d,held=z["held"])
        if kind=="person":
            t["observed"].append(dict(**link,query=z["query"],
                **{k:v for k,v in z.items()if k.endswith(("_head","_pref","_margin","_prob"))},
                **{k:match[k]for k in ("receipt","actor","tool","pair","effect")}))
        assert set(z["tests"])==set(totals.MODES)
        for name in totals.MODES:
            m=z["tests"][name]
            t["choices"].append(dict(**link,kind=kind,mode=name,
                **{k:z[k]for k in ("context","before","change")},
                correct=w.stamp([reference["correct"]]),alternative=w.stamp([reference["other"]]),
                absent=int(not m["legal"]or not m["rival_legal"]),**m))


def study(t,i,tok):
    arms=[a for a in totals.ARMS if (run.folder(BASE,i,a)/"replay.json").is_file()]
    if not arms:return
    codes=run.cases.check(BASE)
    papers=defaultdict(list)
    author.study(papers,i,tok)
    actual={(i,r["arm"],r["form"],r["j"],r["d"]):r for r in papers["items"]}
    assert len(actual)==384
    assert totals.ARMS==run.ARMS and totals.MODES==run.probes.CONDITIONS
    for a in arms:
        root=run.folder(BASE,i,a)
        exam=load(root/"exam.json")
        replay=load(root/"replay.json")
        proof=exam["proof"]
        assert proof==replay["proof"] and proof["seed"]==i and proof["arm"]==a
        assert len(proof["receipts"])==24
        author_row,=[x for x in papers["exam"]if x["arm"]==a]
        assert proof["model"]==author_row["proof"]and proof["verified"]==author_row["restored"]
        assert proof["reader"]==w.digest(run.dustjacket.folder(BASE,i)/"result.json")
        assert proof["code"]=={k:w.digest(Path(__file__).with_name(k+".py"))for k in run.PARTS}
        for f in ("common","far"):
            for j in range(12):
                name=f"{f}_{j}.json"
                x=load(root/name)
                assert proof["receipts"][name]==w.digest(root/name)
                assert x["error"]<.0002 and x["drift"]<.0001 and len(x["rows"])==12
                t["sheets"].append(dict(seed=i,arm=a,form=f,j=j,record=proof["receipts"][name],
                           **{k:x[k]for k in ("source","size","error","drift")}))
                _,expected=run.cases.sheet(codes,f,j)
                source=run.probes.matrix([r["previous"]for r in expected])
                assert source.numel()==x["size"]and w.stamp(source.tolist())==x["source"]
                translate(t,i,a,x,actual,expected)
        totals.scored(t,i,a)
        t["runs"].append(dict(seed=i,arm=a,seconds=exam["seconds"],again=replay["seconds"],
           **{k:proof[k]for k in ("verified","model","reader","source","alphabet")},
           code=w.stamp(proof["code"]),exam=w.digest(root/"exam.json"),replay=w.digest(root/"replay.json")))


def emit():
    t=defaultdict(list)
    tok=author.Tokenizer.from_file(str(BASE/"v2books/edition1/alphabet.json"))
    for i in range(1,4):study(t,i,tok)
    for key,values in t.items():
        for start in range(0,len(values),500):
            report.output("titlepage_%s_%02d.csv"%(key,start//500+1),values[start:start+500])
    print("TITLEPAGE",{k:len(z)for k,z in t.items()})


if __name__=="__main__":emit()
