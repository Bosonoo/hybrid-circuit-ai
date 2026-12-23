"""QUENCH. Verify each original policy, numerical replacement and fresh replay."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quench_run as run
import quench_count as counts
from outturn_scores import read,H,w,performance,Tokenizer,report


def study(t,i,arm,tok):
    root=run.place(Path("."),i,arm)
    base=run.previous.place(Path("."),i,"live")
    if not (H/root/"port.json").exists():return
    previous=read(base/"port.json")
    header=read(root/"port.json")
    assert header["files"]==run.scripts() and previous["files"]==run.previous.scripts()
    assert header["previous"]==previous["policy"]==w.digest(H/base/"bundle.npz")
    assert header["origin"]==report.FILES[(base/"port.json").as_posix()]
    assert header["base"]==previous["data"]!=header["policy"] and header["changed"]>0
    assert (header["arm"],header["seed"])==(arm,i)
    learned=Path(f"v2damper{i}")
    p=read(learned/"replay.json")["proof"]
    assert header["training"]==report.FILES[(learned/"replay.json").as_posix()]
    assert p==read(learned/"exam.json")["proof"]and p["files"]==run.learned.methods()
    key="rc_"+arm
    fit=read(learned/(key+".json"))["training"]
    assert header["adjustment"]==p["runs"][key]==report.FILES[(learned/(key+".json")).as_posix()]
    assert w.digest(H/learned/(key+".f32"))==fit["trained"]
    assert previous["numbers"]["interface"]==fit["start"]
    assert header["numbers"]==dict(previous["numbers"],interface=fit["trained"])
    t["profiles"].append(dict(seed=i,arm=arm,old=header["base"],policy=header["policy"],
           reference=header["previous"],changed=header["changed"],old_input=fit["start"],
           fit=header["adjustment"],method=w.stamp(header["files"]),**header["numbers"]))
    for panel in run.trials.SERIES:
        if not (H/root/panel/"replay.json").is_file():continue
        plans=run.trials.panels(panel)
        collection={}
        for phase,folder in (("prior",base),("revised",root)):
            common=dict(seed=i,arm=arm,phase=phase,panel=panel)
            path=folder/panel
            rec,again=[read(path/(n+".json"))for n in ("exam","replay")]
            q=rec["proof"]
            assert q==again["proof"]and rec["ticks"]==again["ticks"]
            assert q["seed"]==i and q["panel"]==panel and q["desk"]==w.stamp(plans)
            assert q["policy"]==(previous if phase=="prior"else header)["policy"]
            assert q["origin"]==report.FILES[(folder/"port.json").as_posix()]
            assert q["files"]==(run.previous if phase=="prior"else run).scripts()
            assert len(q["records"])==8 and q["arm"]==("live"if phase=="prior"else arm)
            if phase=="prior":prior=q
            else:
                assert q["prior"]==report.FILES[(base/panel/"replay.json").as_posix()]
                assert q["unaided"]==prior["unaided"]
                assert all(q[k]==prior[k]for k in ("cap","quiet","idle","face","atlas"))
            ticks=0
            for j in range(12,20):
                k="case%02d"%j
                task=plans[j]
                item=read(path/(k+".json"))
                assert q["records"][k]==report.FILES[(path/(k+".json")).as_posix()]
                assert item["case"]==j and item["seal"]==w.digest(H/path/(k+".npz"))
                out=item["record"]
                ticks+=out["elapsed"]
                assert not out["down"]and out["identity"]==w.stamp(task)
                if phase=="prior":collection[j]=out
                proof=run.same_start(out,collection[j])
                if phase=="revised":assert item["prefix"]==proof
                rows=performance(tok,task,out,dict(**common,case=j,peer=task["peer"]))
                assert len(rows)==4
                for u,v in zip(rows,out["through"],strict=True):
                    t["turns"].append(dict(**u,snapshot=out["snapshot"],receipt=q["records"][k],
                        prefix=proof,first_move=int(any(v["first"][:2])),extra=sum(z!=3 for z in v["issued"])))
            assert rec["ticks"]==ticks
            t["exams"].append(dict(**common,ticks=ticks,policy=q["policy"],seconds=rec["seconds"],
                again=again["seconds"],desk=q["desk"],leakage=q["invariant"],regular=q["unaided"],
                exam=report.FILES[(path/"exam.json").as_posix()],replay=report.FILES[(path/"replay.json").as_posix()]))
        counts.measure(t,i,arm,panel)


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for arm in run.ARMS:
        for i in (1,2,3):study(t,i,arm,tok)
        counts.complete(t,arm)
    for k,v in t.items():
        for j in range(0,len(v),384):
            report.output("quench_%s_%02d.csv"%(k,j//384+1),v[j:j+384])
    print("QUENCH",len(t["compare"]),t["gate"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit()
