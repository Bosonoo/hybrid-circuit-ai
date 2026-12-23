"""Verify and tabulate every accepted PLOTLINE receipt, including partial fits."""
import sys
from collections import defaultdict
from statistics import median
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import plotline_restore as recover
from plotline_restore import receiver,w
import foreshadow_grade as replay
import chapbook_grade as grade
from plotline_totals import ARMS,panel,comparisons
import report

ROOT=report.DATA.resolve()
PANELS=receiver.wire.PANELS


def read(p):return report.read(p.relative_to(ROOT))


def training(t,key,p,proof):
    h=p/"pre.json"
    final=p/"fit.json"
    pre,fit=read(h),read(final)
    method=fit["method"]
    assert method==pre["method"] and not method["sample"] and method["arm"]==key["arm"]
    assert pre["updates"][-10:]==fit["updates"][:10]
    assert [len(z["updates"])for z in (pre,fit)]==[74,960]
    assert all(fit[k]==pre[k]for k in ("checkpoint","anchor","witness"))
    assert fit["trained"]==w.digest(p/"active.f32")!=method["original"]
    contact=method["contact"]
    assert contact["contacts"]==proof["contacts"] and proof["field"]==contact["field"]
    assert contact["state"]==1042 and contact["precision"]<.001
    rows=[]
    for leg,z in enumerate((pre,fit)):
        for change,wall in zip(z["updates"],z["times"],strict=True):
            count=change["n"]
            assert count==len(rows)+1 if leg==0 else count==len(rows)-9
            grad=change["grad"]
            vals={k:change[k] for k in ("n","text","aux","norm","exact","decision","targets","calls","words")}
            rows.append(dict(**key,leg=leg,repeat=int(leg and count<75),**vals,
                   **dict(zip(("deposit","interpret","use","read","teacher","here","there","binding"),grad,strict=True)),seconds=wall))
    t["steps"].extend(rows)
    core=[x for x in rows if not x["repeat"]]
    assert len(core)==1024 and core[-1]["n"]==1024
    t["fits"].append(dict(**key,count=len(core),batch=method["batch"],trained=fit["trained"],
        weight=method["fork_weight"],head=method["probe"],params=method["params"],parent=method["parent"],frozen=method["immutable"],
        field=contact["field"],signal=contact["contacts"],precision=contact["precision"],
        uniform=contact["order"],fixed=contact["fixed"],initial=method["original"],
        method=w.stamp(method),course=method["input"],parity=method["parity"],proof=proof["net"],
        anchor=fit["anchor"],witness=fit["witness"],checkpoint=fit["checkpoint"],
        start=w.digest(h),finish=w.digest(final),first=core[0]["text"],last=core[-1]["text"],
        median=median(z["seconds"]for z in core),elapsed=pre["seconds"]+fit["seconds"],
        compute=sum(z["seconds"]for z in core),repeated=sum(z["seconds"]for z in rows if z["repeat"]),
        setup=pre["setup"]+fit["setup"]))


def accepted(t,key,path,tok,mask,views,plan):
    arm=key["arm"]
    p=path/("author_"+arm)
    data=read(p/"exam.json")
    repeat=read(p/"replay.json")
    proof=data["proof"]
    local=read(p/"loaded.json")
    assert proof==repeat["proof"] and proof["arm"]==arm and proof["seed"]==key["seed"]
    assert proof["reader"]==plan["files"]["plotline_read.py"]
    assert proof["source"]==plan["files"]["deck.json"]
    assert proof["net"]==local["identity"] and w.digest(p/"exam.json")==local["checked"]
    assert proof["files"]=={n:plan["files"][n+".py"]for n in receiver.SCRIPTS[:3]}
    assert set(proof["records"])=={"%s_%d_%d.json"%idx for idx in PANELS}
    if arm!="original":training(t,key,p,proof)
    else:
        if local["changed"]:assert local["native"]!=proof["net"]
        else:assert local["native"]==proof["net"]
        assert local["parent"]==w.PARENTS[key["seed"]-1]
        assert local["initial"]==read(path/"author_linked"/"fit.json")["method"]["original"]
        t["initial"].append(dict(**key,native=local["native"],initial=local["initial"],changed=local["changed"],
                verified=local["identity"],base=local["parent"],script=w.digest(Path(__file__).with_name("plotline_initial.py"))))
    for idx in PANELS:
        f,d,g=idx
        filename="%s_%d_%d.json"%idx
        record=read(p/filename)
        digest=report.FILES[(p/filename).relative_to(ROOT).as_posix()]
        assert digest==proof["records"][filename]
        receiver.tapes((p/filename).read_bytes(),idx,mask,arm)
        t["proofs"].append(dict(**key,form=f,d=d,part=g,source=digest,
                before=w.stamp({k:u["start"]for k,u in record.items()}),
                after=w.stamp({k:u["end"]for k,u in record.items()})))
        if f=="retained":replay.old(t,key,tok,mask,idx,record)
        else:grade.messages(t,key,tok,mask,idx,record,views)
    t["exam"].append(dict(**key,state=sum(sum(r)for r in proof["state"]),ticks=proof["ticks"],
                  proof=proof["net"],checks=proof["checks"],exam=w.digest(p/"exam.json"),
                  again=w.digest(p/"replay.json"),input=proof["inputs"],course=proof["source"],
                  seconds=data["seconds"],repeat=repeat["seconds"],ready=data["ready"],ready2=repeat["ready"],
                  restored=w.digest(p/"loaded.json"),same=sum(local["equal"]),checked=local["n"],
                  local=local["sample"],matches="".join(str(x)for x in local["equal"])))
    panel(t,key["seed"],arm)


def study(t,i,tok):
    parent,lesson,src,path=recover.paths(ROOT,i)
    arms=[arm for arm in ARMS if (path/("author_"+arm)/"loaded.json").is_file()]
    if not arms:return
    assert ARMS[0]in arms
    assert tuple(receiver.wire.ROUTE.values())==ARMS
    cfg=recover.prepared(ROOT,i)
    assert cfg==read(src/"receipt.json")
    info=read(lesson/"deck.json")
    book=read(parent/"queries.json")
    views=grade.views(i,info["stories"],info["extra"])
    t["sources"].append(dict(seed=i,signal=cfg["files"]["contacts.json"],linked=cfg["files"]["linked.f32"],
           pooled=cfg["files"]["pooled.f32"],ear=cfg["files"]["letter.f32"],arms=len(arms),payload=cfg["parent"],appendix=cfg["addon"],
           plan=w.digest(src/"receipt.json"),writer=cfg["weights"],method=w.stamp(info["files"]),
           source=w.digest(lesson/"deck.json"),queries=w.digest(parent/"queries.json"),
           stories=info["stories"],split=info["split"],messages=info["messages"],pieces=info["pieces"],
           answers=info["answers"],distinct=info["unique"],maximum=info["maximum"],reserved=info["blocked"],
           dialogues=info["payload"]["dialogue.i16"],labels=info["payload"]["forks.i16"],
           branches=info["payload"]["branches.json"]))
    for arm in arms:
        accepted(t,dict(seed=i,arm=arm),path,tok,book["legal"],views,cfg)
    comparisons(t,i,arms)
    fits=[z for z in t["fits"] if z["seed"]==i]
    if len(fits)>1:
        for k in ("initial","course","parent","uniform","fixed","signal"):assert len({z[k]for z in fits})==1
    linked=[z for z in fits if z["arm"]!="pooled"]
    assert len({z["frozen"] for z in linked})<=1
    assert all(z["field"]==cfg["files"]["pooled.f32"if z["arm"]=="pooled"else "linked.f32"]for z in fits)
    if (path/"transport.json").exists() and len(arms)==len(ARMS):
        data=read(path/"transport.json")
        timed=arms
        assert data["proof"]==receiver.stamp(data["checks"])
        assert set(data["checks"])==set(timed)
        for arm in timed:
            p=path/("author_"+arm)
            x=data["returning"][arm]
            assert data["checks"][arm]==w.digest(p/"replay.json")
            for step in (("exam","replay")if arm=="original"else ("pre","fit","exam","replay")):
                t["clock"].append(dict(seed=i,arm=arm,phase=step,**data["phases"][arm+"_"+step],
                            transfer=x["seconds"]if step=="replay"else 0,
                            size=x["length"]if step=="replay"else 0,return_hash=x["value"]))


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):study(t,i,tok)
    for table,rows in t.items():
        for j in range(0,len(rows),600):
            report.output("plotline_%s_%02d.csv"%(table,j//600+1),rows[j:j+600])
    print("PLOTLINE",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
