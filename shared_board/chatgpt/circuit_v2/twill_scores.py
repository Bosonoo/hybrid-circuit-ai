"""Check calibration receipts, two process runs and every unassisted response."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import twill_totals as totals
import twill_run as run
import foreshadow_grade as g
from twill_run import c,learn,cases,w,r,folder
from tokenizers import Tokenizer

H=report.DATA.resolve()


def study(t,i,tok):
    d=folder(H,i)
    if not (d/"confirm.json").is_file():return
    a,b=[w.read(d/(k+".json"))for k in ("fit","confirm")]
    u=a["proof"]
    assert u==b["proof"] and u["seed"]==i and u["program"]==learn.scripts()
    assert u["count"]==4096 and u["old_error"]<.001 and u["ridge"]==c.PENALTY
    assert c.ARMS==totals.ARMS
    encode=cases.alphabet(H)
    pulses=[[1,*encode(s),3,2] for group in cases.practice(i)for s in group]
    assert u["cases"]==w.stamp(pulses)
    for arm in c.ARMS[1:]:
        v=u["parts"][arm]
        assert v["maximum"]<.001 and v["map"]==w.digest(d/(arm+".f32"))
        assert v["count"]*4==(d/(arm+".f32")).stat().st_size
        prev=H/f"v2twoendsr{i}"/arm
        assert v["weight"]==w.digest(prev/"model.pt") and v["earlier"]==w.digest(prev/"fit.json")
        assert v["replay"]==w.digest(prev/"replay.json")
        t["maps"].append(dict(seed=i,arm=arm,**v,seconds=a["timings"][arm],again=b["timings"][arm],
               calibration=w.digest(d/"fit.json"),confirm=w.digest(d/"confirm.json"),
               steps=u["count"],pulses=u["pulses"],practice=u["cases"],target=u["target"],
               code=w.stamp(u["program"]),penalty=u["ridge"]))
    if not (d/"replay.json").is_file():return
    ex,re=[w.read(d/(k+".json"))for k in ("exam","replay")]
    info=ex["proof"]
    assert re["proof"]==info and info["examiner"]==w.digest(Path(run.__file__))
    assert info["code"]==u["program"] and info["check"]==w.digest(d/"confirm.json")
    assert info["calibration"]==w.digest(d/"fit.json")and info["pilot"]==w.digest(d/"probe.json")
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
    totals.combine(t,i)


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in range(1,4):study(t,i,tok)
    for k,rows in t.items():
        for j in range(0,len(rows),720):
            report.output(f"twill_{k}_{j//720+1:02d}.csv",rows[j:j+720])
    print("TWILL",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
