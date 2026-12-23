"""Private runner evidence to reproducible, word-free action measurements."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keybrake_run as run
import keybrake_totals as result
from broadsheet_scores import performance,Tokenizer,report,H,w


def read(p):
    z=report.read(p)
    return z,report.FILES[p.as_posix()]


def study(t,i,tok):
    assert run.ARMS==result.ARMS and run.cases.PANELS==result.PANELS
    linked=run.base.place(Path("."),i,"linked")
    first,seal=read(linked/"port.json")
    assert first["policy"]==w.digest(H/linked/"bundle.npz")
    for arm in run.ARMS:
        source=run.folder(Path("."),i,arm)
        if not (H/source/"port.json").is_file():continue
        port,entry=read(source/"port.json")
        assert port["code"]==run.files()
        assert i==port["seed"]and arm==port["arm"]and port["face"]==first["face"]
        inputs=port["inputs"]
        assert inputs["origin"]==seal and inputs["linked"]==first["policy"]
        numbers=port["numbers"]
        assert numbers["activity"]==30015 and numbers["spelling"]==first["numbers"]["spelling"]
        assert port["added"]==279*int(arm!="original")
        if arm!="original":
            file=Path(f"v2pinionr{i}")/"replay.json"
            job,motor=read(file)
            assert motor==inputs["hand"] and job["proof"]==read(file.with_name("train.json"))[0]["proof"]
        if arm in ("notice","paired"):
            root=Path(("v2damper"if arm=="notice"else"v2keepword")+str(i))
            teacher,origin=read(root/"replay.json")
            assert inputs["teacher"]==origin and teacher["proof"]==read(root/"exam.json")[0]["proof"]
            fit,learn=read(root/("rc_"+arm+".json"))
            assert inputs["fit"]==learn==teacher["proof"]["runs"]["rc_"+arm]
            assert fit["training"]["start"]==first["numbers"]["interface"]
            assert numbers["interface"]==fit["training"]["trained"]==w.digest(H/root/("rc_"+arm+".f32"))
        else:assert numbers==first["numbers"]
        t["models"].append(dict(seed=i,arm=arm,bundle=port["policy"],contract=entry,
                 motor=inputs.get("hand",""),intake=inputs.get("fit",""),adjusted=port["added"],
                 linked=inputs["linked"],changed=port["changed"],**numbers))
        for panel in result.PANELS:
            path=source/panel
            if not (H/path/"replay.json").is_file():continue
            a,exam=read(path/"exam.json")
            b,replay=read(path/"replay.json")
            z=a["proof"]
            assert z==b["proof"] and a["ticks"]==b["ticks"]and z["port"]==entry
            assert z["arm"]==arm and z["seed"]==i and z["panel"]==panel and z["code"]==port["code"]
            plans=run.cases.plans(panel)
            assert z["plans"]==w.stamp(plans) and len(z["records"])==8
            old=z["old"]
            assert bool(old)==(arm=="original"and panel!="reverse")
            if old:
                base=linked/panel
                q=read(base/"exam.json")[0]["proof"]
                assert q==read(base/"replay.json")[0]["proof"]and q["desk"]==z["plans"]
                assert q["policy"]==first["policy"] and q["files"]==run.base.scripts()
            ticks=0
            for j in range(12,20):
                name="case%02d"%j
                item,proof=read(path/(name+".json"))
                assert item["case"]==j and z["records"][name]==proof
                assert item["seal"]==w.digest(H/path/(name+".npz"))
                plan=plans[j]
                out=item["record"]
                assert not out["down"]and out["identity"]==w.stamp(plan)
                if old:
                    original,digest=read(base/(name+".json"))
                    assert q["records"][name]==digest and original["record"]==out and old[name]==w.stamp(out)
                ticks+=out["elapsed"]
                header=dict(seed=i,arm=arm,panel=panel,case=j,peer=plan["peer"])
                data=performance(tok,plan,out,header)
                for line,step in zip(data,out["through"],strict=True):
                    t["turns"].append(dict(**line,snapshot=out["snapshot"],receipt=proof,
                       emission=w.stamp(step["issued"]),first_move=int(any(step["first"][:2])),
                       extra=sum(m!=3 for m in step["issued"]),stop_current=step["votes"][-3]if step["votes"]else -1))
            assert ticks==a["ticks"]
            t["runs"].append(dict(seed=i,arm=arm,panel=panel,exam=exam,replay=replay,
                       bundle=port["policy"],atlas=z["atlas"],plan=z["plans"],bypass=z["sensor"],
                       compare=len(old),lessons=z["lesson_strings"],ticks=ticks,seconds=a["seconds"],again=b["seconds"]))
    result.validate_further(t,i)
    result.aggregate(t,i)


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        if any((H/run.folder(Path("."),i,a)/"port.json").is_file()for a in run.ARMS):study(t,i,tok)
    for k,v in t.items():
        for j in range(0,len(v),384):
            report.output("keybrake_%s_%02d.csv"%(k,j//384+1),v[j:j+384])
    print("KEYBRAKE",len(t["runs"]),t["decision"])


if __name__=="__main__":emit()
