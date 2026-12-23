"""LINEHOLD. Reconstruct every comparison directly from the sealed cases."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import linehold_run as run
import linehold_totals as result
from keybrake_scores import read,performance,Tokenizer,report,H,w


def study(t,i,a,tok):
    assert run.ARMS==result.ARMS and run.cases.PANELS==result.PANELS
    source=run.prior.folder(Path("."),i,a)
    trial=run.folder(Path("."),i,a)
    for panel in result.PANELS:
        old,new=source/panel,trial/panel
        if not (H/new/"replay.json").is_file():continue
        port,seal=read(source/"port.json")
        assert port["code"]==run.prior.files()and (port["seed"],port["arm"])==(i,a)
        plans=run.cases.plans(panel)
        first,ref=read(old/"replay.json")
        first=first["proof"]
        assert first==read(old/"exam.json")[0]["proof"]and first["port"]==seal
        assert first["code"]==port["code"]and first["plans"]==w.stamp(plans)
        x,exam=read(new/"exam.json")
        y,replay=read(new/"replay.json")
        proof=x["proof"]
        assert proof==y["proof"]and proof["code"]==run.files()and proof["cases"]==ref
        assert proof["port"]==seal and port["policy"]==proof["policy"]
        for k in ("seed","arm","panel","sensor","integrity"):assert proof[k]==first[k]
        assert (proof["seed"],proof["arm"],proof["panel"])==(i,a,panel)
        ticks=0
        for j in range(12,20):
            name="case%02d"%j
            base,item=read(old/(name+".json"))
            changed,hit=read(new/(name+".json"))
            assert item==first["records"][name]==changed["source"]and hit==proof["records"][name]
            assert w.digest(H/old/(name+".npz"))==base["seal"]
            assert base["case"]==changed["case"]==j
            before,after=base["record"],changed["record"]
            assert before["through"][0]==after["through"][0]
            assert before["through"][1]["first"]==after["through"][1]["first"]
            plan=plans[j]
            assert before["snapshot"]==after["snapshot"] and before["boundary"]==after["boundary"]
            ticks+=after["elapsed"]-after["boundary"]
            for mode,out,digest in (("prior",before,item),("revised",after,hit)):
                assert out["identity"]==w.stamp(plan)and not out["down"]
                header=dict(seed=i,intake=a,arm=mode,panel=panel,case=j,peer=plan["peer"])
                rows=performance(tok,plan,out,header)
                for k,(line,step) in enumerate(zip(rows,out["through"],strict=True)):
                    back=out["through"][0]if k==1 else step
                    original=back["check"].get("words",[])
                    full=step["issued"]
                    if k==1 and out["held"]:full=back["issued"]+full
                    t["turns"].append(dict(**line,snapshot=out["snapshot"],receipt=digest,
                          whole=w.stamp(full),fresh=w.stamp(original),first_move=int(any(step["first"][:2])),
                          extra=sum(m!=3 for m in step["issued"]),stop_current=step["votes"][-3]if step["votes"]else -1))
        assert ticks==x["ticks"]==y["ticks"]
        t["runs"].append(dict(seed=i,intake=a,panel=panel,source=ref,policy=port["policy"],origin=seal,
                   exam=exam,replay=replay,method=w.stamp(proof["code"]),ticks=ticks,seconds=x["seconds"],
                   again=y["seconds"]))
    result.total(t,i,a)


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        for a in result.ARMS:study(t,i,a,tok)
    for k,v in t.items():
        for j in range(0,len(v),384):
            report.output("linehold_%s_%02d.csv"%(k,j//384+1),v[j:j+384])
    print("LINEHOLD",len(t["runs"]),t["decision"])


if __name__=="__main__":emit()
