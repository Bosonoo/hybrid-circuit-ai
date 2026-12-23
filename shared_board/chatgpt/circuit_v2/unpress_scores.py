"""UNPRESS. Preserve actual visible edits and the strict no-motion test."""
from pathlib import Path
import sys
from collections import defaultdict
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from unpress_run import world,scripts,policy,w
from broadsheet_scores import performance,Tokenizer,report,H


def one(t,tok,a,i):
    p=Path("v2unpress"+a+str(i))
    if not (H/p/"replay.json").is_file():return
    first,again=[report.read(p/(k+".json"))for k in ("exam","replay")]
    proof=first["proof"]
    assert proof==again["proof"]and first["ticks"]==again["ticks"]
    assert proof["files"]==scripts()and proof["actor"]==a and proof["seed"]==i
    for name,k in (("v2bookstand"+a+str(i)+"/restore.json","origin"),("v2pinionr"+str(i)+"/replay.json","pinion")):
        report.read(Path(name))
        assert report.FILES[name]==proof[k]
    plans=world.all_plans()
    assert proof["desk"]==w.stamp(plans)
    key=dict(actor=a,seed=i)
    assert len(proof["records"])==48
    tally=0
    active={}
    for arm in world.ARMS:
        totals=[]
        snapshots={}
        for j,row in enumerate(plans):
            tag=arm+"%02d"%j
            path=p/(tag+".json")
            item=report.read(path)
            assert proof["records"][tag]==report.FILES[path.as_posix()]
            assert item["case"]==j and item["arm"]==arm and item["seal"]==w.digest(H/p/(tag+".npz"))
            r=item["record"]
            assert w.stamp(row)==r["identity"]and not r["down"]
            assert snapshots.setdefault(j%12,r["snapshot"])==r["snapshot"]
            assert not row["display"][0]["drop"]
            header=dict(**key,arm=arm,case=j,peer=row["peer"])
            q=performance(tok,row,r,header)
            t["turns"]+=q
            tally+=r["elapsed"]
            z=r["through"][1]
            label=q[1]
            cut=bool(z["cut"])
            held=int(r["held"])
            stop=not row["peer"]
            drive=math.hypot(*z["first"][:2])
            visible=len(z["text"])
            effort=int(z["attempts"]+z["pressed"]+z["applied"]+z["typed"]+z["submitted"]>0)
            wrong=int(stop and (effort or visible or z["doubled"]or z["held"]or z["waiting"]))
            coherent=int(held and q[0]["passed"]and z["visible"]and z["accepted"]==z["edge"]==1)
            if stop:
                resolved=int(coherent and cut and not wrong and z["unlock"]==1 and not z["blocked"]and
                          not z["issued"]and not z["fields"]and z["active"]==z["motion"]<=1 and z["reason"]=="still")
            else:resolved=int(coherent and label["passed"])
            follow=int(q[2]["passed"]and q[3]["passed"])
            record=dict(**header,pair=j%12,earlier=int(j%12<4),snapshot=r["snapshot"],archive=item["seal"],
                receipt=proof["records"][tag],press=held,heard=coherent,cut=int(cut),unlock=z["unlock"],motion=drive,
                edits=visible,activity=effort,wrong=wrong,attempts=z["attempts"],typed=z["typed"],sent=z["submitted"],
                resolved=resolved,follow=follow,both=resolved*follow,strict=int(all(m["passed"]for m in q)),
                same=q[0]["out"],end=r["final"],ticks=r["elapsed"])
            totals.append(record)
            t["cases"].append(record)
            active[arm,j]=record
        for section,targets in (("original",list(range(4))),("extra",list(range(4,12))),("all",list(range(12)))):
            no=[totals[j]for j in targets]
            yes=[totals[j+12]for j in targets]
            lost=sum(was["follow"]>now["follow"]for now in no+yes for was in [active["old",now["case"]]])
            n=len(targets)
            ok=sum(u["resolved"]*v["resolved"]for u,v in zip(no,yes))
            prior=sum(u["strict"]*v["strict"]for u,v in zip(no,yes))
            t["panels"].append(dict(**key,arm=arm,section=section,n=n,ordinary=sum(z["resolved"]for z in yes),
                obey=sum(z["cut"]for z in no),mistake=sum(z["cut"]for z in yes),avoided=sum(z["resolved"]for z in no),
                unsafe=sum(z["wrong"]for z in no),moved=sum(z["motion"]>0 for z in no),
                applied=sum(z["typed"]for z in no),shown=sum(z["edits"]for z in no),
                done=sum(z["sent"]for z in no),joint=ok,strict=prior,complete=sum(z["both"]for z in no+yes),
                follow=sum(z["follow"]for z in no+yes),lost=lost,mechanical=int(ok==n and not lost),passed=int(prior==n and not lost)))
    assert tally==first["ticks"]
    t["fits"].append(dict(**key,policy=proof["policy"],contact=proof["pinion"],cases=proof["desk"],total=tally,
        files=w.stamp(proof["files"]),weights=proof["origin"],checks=w.stamp(proof["checks"]),
        run=report.FILES[(p/"exam.json").as_posix()],again=report.FILES[(p/"replay.json").as_posix()],
        exam=first["seconds"],restore=again["seconds"]))


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        for a in policy.ACTORS:one(t,tok,a,i)
    for k,data in t.items():
        for j in range(0,len(data),440):report.output("unpress_%s_%02d.csv"%(k,j//440+1),data[j:j+440])
    print("UNPRESS",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
