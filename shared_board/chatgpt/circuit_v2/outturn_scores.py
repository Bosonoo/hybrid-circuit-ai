"""Validate prior/revised policy and replay, then count all paired visits."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import outturn_run as run
import bookroom_run as old
from broadsheet_scores import performance,Tokenizer,report,H,w
from outturn_count import measure


def read(p):return report.read(p)


def source(t,i):
    a="live"
    p=run.place(Path("."),i,a)
    original=old.place(Path("."),i,a)
    if not (H/p/"port.json").is_file():return False
    x=read(p/"port.json")
    y=read(original/"port.json")
    assert y["files"]==old.scripts()and x["files"]==run.scripts()
    assert y["policy"]==w.digest(H/original/"bundle.npz")==x["previous"]
    assert w.digest(H/p/"bundle.npz")==x["policy"]
    assert x["numbers"]==dict(y["numbers"],contact=275,placement=4)
    assert report.FILES[(original/"port.json").as_posix()]==x["origin"]
    hand=Path("v2pinionr"+str(i))/"replay.json"
    assert read(hand)["proof"]==read(hand.with_name("train.json"))["proof"]
    assert report.FILES[hand.as_posix()]==x["pinion"]
    assert x["seed"]==y["seed"]==i and x["face"]==y["face"]
    t["bundles"].append(dict(seed=i,original=x["previous"],adjusted=x["policy"],bytes=x["bytes"],
        prior=x["origin"],seal=report.FILES[(p/"port.json").as_posix()],motor=x["pinion"],
        method=w.stamp(x["files"]),**x["numbers"]))
    return True


def study(t,i,tok):
    if not source(t,i):return
    paths={"prior":old.place(Path("."),i,"live"),"revised":run.place(Path("."),i,"live")}
    for g in run.trials.SERIES:
        if not all((H/path/g/"replay.json").is_file()for path in paths.values()):continue
        plans=run.trials.panels(g)
        for a,path in paths.items():
            header=dict(arm=a,seed=i,panel=g)
            records=path/g
            rec,replay=[read(records/(s+".json"))for s in ("exam","replay")]
            q=rec["proof"]
            assert q==replay["proof"] and rec["ticks"]==replay["ticks"]
            assert q["arm"]=="live" and q["seed"]==i and q["panel"]==g
            assert q["desk"]==w.stamp(plans)
            assert q["files"]==(old if a=="prior"else run).scripts()
            assert q["policy"]==read(path/"port.json")["policy"]and q["origin"]==report.FILES[(path/"port.json").as_posix()]
            assert len(q["records"])==(20 if a=="prior"else 8)
            ticks=0
            for j in range(12,20):
                k="case%02d"%j
                plan=plans[j]
                assert plan["task"]=="contact"
                item=read(records/(k+".json"))
                assert q["records"][k]==report.FILES[(records/(k+".json")).as_posix()]
                assert item["case"]==j and item["seal"]==w.digest(H/records/(k+".npz"))
                out=item["record"]
                assert not out["down"]and out["identity"]==w.stamp(plan)
                ticks+=out["elapsed"]
                data=performance(tok,plan,out,dict(**header,case=j,peer=plan["peer"]))
                assert len(data)==4
                for d,z in zip(data,out["through"],strict=True):
                    t["turns"].append(dict(**d,snapshot=out["snapshot"],receipt=q["records"][k],
                        first_move=int(any(z["first"][:2])),extra=sum(m!=3 for m in z["issued"])))
            if a=="revised":assert ticks==rec["ticks"]
            t["exam"].append(dict(**header,policy=q["policy"],method=w.stamp(q["files"]),ticks=ticks,
                exam=report.FILES[(records/"exam.json").as_posix()],replay=report.FILES[(records/"replay.json").as_posix()],
                invariant=q["invariant"],leakage=q["unaided"],cases=8,frames=rec["ticks"],
                seconds=sum(rec["cost"]["case%02d"%j]for j in range(12,20)),
                again=sum(replay["cost"]["case%02d"%j]for j in range(12,20))))
        pairs,stats,delta=measure(t["turns"],i,g)
        t["pairs"].extend(pairs)
        t["counts"].extend(stats)
        t["decision"].append(delta)
        print("OUTTURN",delta)


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):study(t,i,tok)
    for k,v in t.items():report.output("outturn_"+k+".csv",v)


if __name__=="__main__":emit()
