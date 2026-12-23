"""Check paired practice, two process runs and every unassisted response."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import custody_totals as totals
import custody_run as run
import foreshadow_grade as g
from custody_run import c,learn,cases,w,r,folder
from tokenizers import Tokenizer

H=report.DATA.resolve()


def study(t,i,tok):
    d=folder(H,i)
    if not (d/"confirm.json").is_file():return
    z={k:w.read(d/(k+".json"))for k in ("check","pre","fit","confirm")}
    first,prior,u,loaded=[y["proof"]for y in z.values()]
    config=u["config"]
    assert all(config==y["proof"]["config"]for y in z.values())
    assert config["scripts"]==learn.scripts()and config["seed"]==i
    assert config["steps"]==1024 and config["rows"]==32768 and not config["overlap"]
    assert config["rate"]==.003 and config["cost"]==.001
    assert c.ARMS==totals.ARMS and first["width"]==c.SIZE
    assert all(config[k]==v for k,v in learn.topic.checks(i).items())
    source={k:w.digest(d/(k+".json"))for k in z}
    assert all(y["check"]==source["check"]for y in (prior,u,loaded))
    assert u["pre"]==source["pre"]and loaded["fit"]==source["fit"]
    assert prior["restart"]==u["restart"] and prior["trace"][100:]==u["trace"][:10]
    assert prior["checkpoint"]==w.digest(d/"step100.pt")
    assert loaded["tests"]==u["tests"]
    steps=prior["trace"][:100]+u["trace"]
    assert len(steps)==1024 and len(prior["trace"])==110
    for arm in c.ARMS[1:]:
        assert u["final"][arm]==w.digest(d/(arm+".f32"))
        before=first["tests"][arm]
        after=u["tests"][arm]
        assert before["input"]==after["input"]and before["target"]==after["target"]
        assert max(v["parallel"]for v in (before,after))<.001 and before["original"]<1e-5
        t["maps"].append(dict(seed=i,arm=arm,checksum=u["final"][arm],steps=len(steps),
                count=first["counts"][arm],size=first["width"],practice=config["practice"],
                overlap=config["overlap"],held=config["exam"],groups=config["rows"]//32,
                normal=before["ordinary"],neutral=before["original"],difference=after["original"],
                serial=after["parallel"],prefix=after["proof"],different=after["different"],
                coordinate=after["reply"],code=w.stamp(config["scripts"]),first=prior["initial"][arm],
                restored=u["restart"][arm],checkpoint=prior["checkpoint"],
                elapsed=sum(z[s]["timing"][arm]for s in ("pre","fit")),
                early_target=prior["supervision"],later_target=u["supervision"],**source))
        for step,row in enumerate(steps,1):
            loss,mse,penalty,norm=row[arm]
            t["updates"].append(dict(seed=i,arm=arm,step=step,loss=loss,mse=mse,
                     penalty=penalty,norm=norm,repeat=int(101<=step<=110)))
    if not (d/"replay.json").is_file():return
    ex,re=[w.read(d/(k+".json"))for k in ("exam","replay")]
    info=ex["proof"]
    assert re["proof"]==info and info["examiner"]==w.digest(Path(run.__file__))
    assert info["code"]==config["scripts"] and info["check"]==w.digest(d/"confirm.json")
    assert info["calibration"]==w.digest(d/"fit.json")and info["pilot"]==w.digest(d/"probe.json")
    assert info["common_code"]==w.digest(Path(__file__).with_name("twill_run.py"))
    pilot=w.read(d/"probe.json")["proof"]
    assert all(pilot[k]==v for k,v in info.items()if k in pilot) and set(pilot["checks"])==set(c.ARMS)
    src=H/f"v2seafoldcourse{i}"/"queries.json"
    assert info["parent"]["trials"]==w.digest(src)
    assert info["parent"]["fit"]==w.digest(H/f"v2rattan{i}/full_linked/fit.json")
    book=w.read(src)
    groups,roll=run.material(H,i,book)
    assert w.stamp(groups)==info["worlds"] and r.freeze(roll.float())==info["draws"]
    assert set(groups)==set(info["items"])
    practice=g.views(i,w.read(H/f"v2foreshadow{i}/deck.json")["stories"])
    targets={k:z for k,_,z in (*cases.held(),*cases.longer())}
    tags=dict(cases.batches())
    mask=book["legal"]
    old=defaultdict(dict)
    for k,code in info["items"].items():
        p=d/(k+".json")
        assert w.digest(p)==code
        groups0=w.read(p)
        assert set(groups0)==set(c.ARMS)
        for arm in c.ARMS:
            base=dict(seed=i,arm=arm)
            sheet=groups0[arm]
            tape=sheet["record"]
            t["receipts"].append(dict(**base,batch=k,incoming=w.stamp(groups[k]),before=sheet["before"],
                    start=tape["start"],end=tape["end"],response=w.stamp(tape),receipt=code))
            if k.startswith("old_"):
                _,part,n=k.split("_")
                old[arm,int(part)][n]=tape
                continue
            long=k in cases.EXTRA
            results=g.decode(tape,tok,mask,192 if long else 12)
            for tag,result in zip(tags[k],results,strict=True):
                panel,j,change=tag
                ref=targets[tag]
                head=dict(**base,panel=panel,j=j,d=change)
                if not long:
                    correct=g.grade.short(result,ref)
                    t["jobs"].append(dict(**head,exact=correct,empty=int(not result["ids"]),
                       ended=int(result["reason"]=="end"),terms=len(result["ids"]),blocked=result["blocked"],
                       target=w.stamp(ref),given=w.stamp(result["ids"])))
                else:
                    z=g.action(tok,ref,result,practice)
                    yes=z["event"]*z["structure"]*z["right"]*z["role"]*z["tool"]*z["signal"]
                    t["stories"].append(dict(**head,complete=yes,**z))
    for arm in c.ARMS:
        base=dict(seed=i,arm=arm)
        for part in (0,1):
            g.old(t,base,tok,mask,("retained",0,part),old[arm,part])
        t["authors"].append(dict(**base,**info["arms"][arm],ticks=ex["ticks"][arm],
               repeat=re["ticks"][arm],parent=info["parent"]["net"],
               calibration=info["calibration"],check=info["check"],examiner=info["examiner"]))
    t["tests"].append(dict(seed=i,seconds=ex["seconds"],again=re["seconds"],exam=w.digest(d/"exam.json"),
                 replay=w.digest(d/"replay.json"),pilot=info["pilot"],cases=info["worlds"],draws=info["draws"]))
    # Same device and same baseline replies. Compare numerical token identities
    # to TWILL as a check on the migration before combining the two series.
    tw=H/f"v2twill{i}"
    if (tw/"replay.json").is_file():
        original=w.read(tw/"replay.json")["proof"]
        assert all(info[k]==original[k]for k in ("worlds","draws","parent"))
        for batch,code in original["items"].items():
            assert w.digest(tw/(batch+".json"))==code
            assert w.read(tw/(batch+".json"))["linked"]==w.read(d/(batch+".json"))["linked"]
        t["repeat"].append(dict(seed=i,count=len(original["items"]),old=w.digest(tw/"replay.json"),
                 new=w.digest(d/"replay.json")))
    totals.combine(t,i)


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in range(1,4):study(t,i,tok)
    for k,rows in t.items():
        for j in range(0,len(rows),720):
            report.output(f"custody_{k}_{j//720+1:02d}.csv",rows[j:j+720])
    print("CUSTODY",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
