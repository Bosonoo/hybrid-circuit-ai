"""BRIDGEWORK. Digest-only recount, no forward call and no text in the outputs."""
from collections import defaultdict
from pathlib import Path
import sys
import math
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import bridgework_cases as c

ROOT=report.DATA.resolve()


def digest(p):return sha256(p.read_bytes()).hexdigest()


def read(p):return report.read(p.relative_to(ROOT))


def ids(a):
    assert all(isinstance(t,int) and -1<=t<4096 for t in a)
    out=[v for v in a if v>=0]
    assert out and out+[-1]*(len(a)-len(out))==a
    assert 3 not in out[:-1] and (len(out)==len(a)or out[-1]==3)
    return out


def summary(items):
    n=len(items)
    by=defaultdict(list)
    for r in items:by[r["j"]].append(r)
    return dict(n=n,groups=len(by),whole=sum(all(r["hit"]for r in group)for group in by.values()),
      permission=round(sum(r["gate"]for r in items)/n,7),
      **{k:sum(x[k]for x in items)for k in ("hit","swap","quiet","stop","invalid","same",
           "fixed","lost","new_speech","new_short","short")})


def one(a,i,t):
    p=ROOT/("v2bridgework"+a+str(i))
    if not (p/"settings.json").exists():return
    key=dict(actor=a,seed=i)
    cfg=read(p/"settings.json")
    assert cfg["author"]==a and cfg["seed"]==i and cfg["trainable"]==263
    assert all(digest(Path(__file__).with_name(n+".py"))==v for n,v in cfg["method"].items())
    info,train,exam,tok,words,pieces=c.material(ROOT,i)
    assert all(cfg[k]==v for k,v in info.items())
    check=read(p/"parity.json")
    parent=ROOT/("v2knotwork"+str(i))/(cfg["lexical"]+".json")
    assert read(parent)["learned"]==cfg["fixed"] and cfg["origin"]==digest(parent)
    setup=digest(p/"settings.json")
    record=dict(**key,setup=setup,source=cfg["parent"]["sha256"],extra=cfg["fixed"],
        size=cfg["size"],trainable=cfg["trainable"],training=cfg["training"],
        unique=cfg["unique"],held=cfg["held"],test=cfg["exam"],practice=cfg["train"],
        rate=cfg["rate"],batch=cfg["batch"],epochs=10,seed_fit=cfg["trial"],
        disagreement=max(check["difference"]),parity=digest(p/"parity.json"),
        fit="",exam="",replay=0,seconds=-1.,learned="",shuffle="")
    t["fits"].append(record)
    if not (p/"fit.json").exists():return
    fitted=read(p/"fit.json")
    assert fitted["qa"]==record["parity"]and fitted["settings"]==setup
    record["fit"]=digest(p/"fit.json")
    record["seconds"]=fitted["seconds"]
    for kind in ("learned","shuffle"):
        m=fitted["models"][kind]
        assert len(m["samples"])==c.STEPS and m["model"]==digest(p/(kind+".npz"))
        record[kind]=m["numerical"]
        for j,row in enumerate(m["samples"],1):
            assert row["step"]==j and math.isfinite(row["norm"]+row["loss"])
            t["steps"].append(dict(**key,model=kind,**row))
    if not (p/"exam.json").exists():return
    record["exam"]=digest(p/"exam.json")
    if (p/"replay.json").exists():
        assert read(p/"replay.json")==dict(exam=record["exam"],order="back",parity=record["parity"])
        record["replay"]=1
    raw=read(p/"exam.json")
    assert raw["fit"]==record["fit"]
    answers=raw["results"]
    assert set(answers)==set(cfg["arms"])and all(len(row)==len(exam)for row in answers.values())
    address={(panel,j,w,k):c.target(tok,y)for panel,j,w,k,x,y in exam}
    supports={tuple(int(v)for v in row if v>=0)for row in pieces}
    tally={}
    for arm in cfg["arms"]:
        collection=defaultdict(list)
        for z,(panel,j,w,k,query,y) in enumerate(exam):
            result=answers[arm][z]
            old=ids(answers["off"][z]["ids"])
            out=ids(result["ids"])
            assert len(result["ids"])==(c.OPEN if y is None else c.PERTURN)
            want=address[panel,j,w,k]
            changed=address.get((panel,j,w^1,k),[])
            preserve=out==old
            story=y is None
            ok=preserve if story else out==want
            oldok=story or old==want
            assert 0.<=result["permission"]<=1.
            short=int(tuple(out)in supports)
            row=dict(**key,arm=arm,ncase=z,panel=panel,j=j,world=w,task=k,
                given=c.c.signature(query)[:24],issued=c.c.signature(out)[:24],
                target=c.c.signature(want)[:24] if not story else "",
                length=len(out),gate=round(result["permission"],7),
                hit=int(ok),swap=int(bool(changed)and out==changed and changed!=want),
                quiet=int(out==[3]),stop=int(out[-1]==3),invalid=int(any(t<8 and t!=3 for t in out)),
                same=int(preserve),fixed=int(ok and not oldok),lost=int(oldok and not ok),
                new_speech=int(k=="stop"and old==[3]and out!=[3]),short=short,
                new_short=int(short and tuple(old)not in supports))
            t["cases"].append(row)
            if story:
                collection["opening"].append(row)
                collection[panel+"_story"].append(row)
            else:
                collection[panel].append(row)
                collection[panel+"_"+k].append(row)
        for panel,group in collection.items():
            s=summary(group)
            tally[arm,panel]=s
            t["panels"].append(dict(**key,arm=arm,panel=panel,**s))
    hits=lambda arm,p:tally[arm,p]["hit"]
    result=lambda k:tally["learned",k]
    a1=result("common")
    a2=result("novel")
    a3=result("challenge")
    gain=min(hits("learned",k)-hits("off",k)for k in ("common","novel"))
    control=int(a2["hit"]>hits("shuffle","novel")or
                hits("learned","retain")-hits("shuffle","retain")>=5)
    drop=max(hits("off","retain_"+k)-hits("learned","retain_"+k)for k in c.c.TYPES[4:])
    new=result("retain")["new_speech"]
    writing=result("opening")["hit"]
    gate=int(record["replay"]and a1["hit"]>=.8*288 and a2["hit"]>=.7*288
             and gain>=.2*288 and control and drop<=1 and not new and writing>=.95*192)
    entry=dict(**key,common=a1["hit"],novel=a2["hit"],challenge=a3["hit"],
               minimum_gain=gain,control=control,maximum_drop=drop,new_speech=new,
               unchanged=writing,whole_common=a1["whole"],whole_novel=a2["whole"],
               pass_core=gate,pass_challenge=int(a3["hit"]>=.7*96),
               candidate=int(gate and a3["hit"]>=.7*96),
               strong=int(gate and a3["hit"]>=.7*96 and a1["whole"]>=18 and a2["whole"]>=12),
               replay=record["replay"])
    t["decisions"].append(entry)
    print(*entry.values())


def emit():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for i in (1,2,3):
        for a in c.AUTHORS:one(a,i,t)
    print({k:len(v)for k,v in t.items()})
    for name,rows in t.items():
        n=3000
        for j in range(0,len(rows),n):
            file="bridgework_%s_%02d.csv"%(name,1+j//n)
            report.output(file,rows[j:j+n])
            assert (report.HERE/"metrics"/file).stat().st_size<950000


if __name__=="__main__":emit()
