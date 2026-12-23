"""GATEHOUSE and LIFECASE. Export counts and digests only. No text or tensors."""
from collections import defaultdict
from pathlib import Path
import re
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import gatehouse_run as run
import lifecase_control as alternate
import gatehouse_visit as visit
from gatehouse_run import c,l,base,old,digest,weights
import samewindow_scores as desk

ROOT=report.DATA.resolve()


def read(p):
    return report.read(p.relative_to(ROOT))


def write(path,items):
    if not items:return
    assert all(type(v)in (int,float,bool) or (isinstance(v,str)and re.fullmatch("[A-Za-z0-9_+.=-]{0,80}",v))
               for row in items for v in row.values())
    report.output(path+".csv",items)
    assert (report.HERE/"metrics"/(path+".csv")).stat().st_size<940000


def packaged(a,i,t):
    p=base.folder(ROOT,a,i)
    mark=p/"settings.json"
    if not mark.is_file():return
    config=read(mark)
    assert config["files"]==(alternate.stages() if a=="bareequalres" else base.stages()) and (config["actor"],config["seed"])==(a,i)
    assert len(config["control"]["cases"])==6
    actor,font=base.cradle(p)
    assert digest(actor)==config["checkpoint"] and digest(font)==config["font"]
    key=dict(actor=a,seed=i)
    row=dict(**key,settings=digest(mark),pilot=c.signature(config["control"]))
    for f in ("source","alphabet","checkpoint","font","size","arrays","fvalues","content","torch"):
        row[f]=config[f]
    for mode,mod in base.MODES.items():
        q=p/mode
        parent=mod.folder(ROOT,a,i)
        pilot=0
        num=0
        for j in range(16):
            f=mod.file(q,j)
            if not f.is_file():continue
            v=read(f)
            assert v["settings"]==base.stamp(dict(seal=base.stamp(config),mode=mode))
            if v["verified"]:assert digest(mod.witness(q,j))==v["snapshot"]
            num+=1
        row[mode+"_observed"]=num
        for n in (4,16):
            proof=q/("replay%d.json"%n)
            comp=q/("compared%d.json"%n)
            ids=base.FIRST if n==4 else range(16)
            if proof.exists():
                done=read(proof)
                assert done["checks"]==[digest(mod.file(q,j))for j in ids]
                assert done["record"]==dict(seal=base.stamp(config),mode=mode)
            row[mode+"_replay"+str(n)]=int(proof.is_file())
            row[mode+"_confirmed"+str(n)]=int(comp.is_file())
            if not comp.is_file():continue
            assert proof.is_file() and (pilot or n==4)
            out=read(comp)
            assert out["proof"]==base.stamp(done)
            pilot=1
            for sample,j in zip(out["rows"],ids,strict=True):
                x,y=mod.file(q,j),mod.file(parent,j)
                current,earlier=read(x),read(y)
                assert current["score"]==earlier["score"]
                assert sample["current"]==digest(x)and sample["base"]==digest(y)
                assert sample["j"]==j and sample["scores"]==base.stamp(current["score"])
                s=current["score"]["summary"]
                t["lifecase_checks"].append(dict(**key,mode=mode,stage=n,**sample,
                    correct=s["correct"],ticks=s["ticks"],success=s["success"],history=s["history"],
                    cut=s["cut"],state=s["last"],comparison=digest(comp)))
    t["lifecase_packs"].append(row)


def panel_score(rows,key,arm,origin):
    good=lambda r:r[arm]==r["want"]
    oldgood=lambda r:r[origin]==r["want"]
    wrong=lambda r:r[arm] in (0,1) and not good(r)
    harm=lambda r:wrong(r) and r[arm]!=r[origin]
    exact=defaultdict(list)
    for x in rows:exact[x["n"]].append(x)
    assert all(sorted(r["layout"]for r in v)==[0,1]for v in exact.values())
    both=[v[0] for v in exact.values()if all(map(good,v))]
    match={z["n"] for z in both}
    unique=defaultdict(list)
    patterns=defaultdict(list)
    for v in exact.values():
        k=v[0]
        unique[k["wording"]].append(k["n"])
        patterns[k["panel"],k["group"]].append(k["n"])
    count=lambda f:sum(all(n in match for n in group)for group in f.values())
    return dict(**key,arm=arm,n=len(exact),hits=len(both),unique=len(unique),
        distinct=count(unique),groups=len(patterns),intact=count(patterns),
        harms=sum(any(map(harm,v))for v in exact.values()),
        wrong=sum(any(map(wrong,v))for v in exact.values()),
        forbidden=sum(any(wrong(r)and r["want"]==2 for r in v)for v in exact.values()),
        repaired=sum(not all(map(oldgood,v))and all(map(good,v))for v in exact.values()),
        spoiled=sum(all(map(oldgood,v))and not all(map(good,v))for v in exact.values()),
        layout=sum(v[0][arm]!=v[1][arm] for v in exact.values()))


def fit(a,i,t):
    p=run.folder(ROOT,a,i)
    if not (p/"settings.json").exists():return
    config=read(p/"settings.json")
    key=dict(actor=a,seed=i)
    mark=digest(p/"settings.json")
    assert config["course"]==run.SCHEDULE[i-1] and config["panels"]==run.PANEL
    assert all(digest(Path(__file__).with_name(k+".py"))==v for k,v in config["files"].items())
    check=read(p/"check.json")
    record=dict(**key,settings=mark,available=0,replay=0,rendered=check["rendered"],cases=check["cases"],
                practice=check["count"],readback=check["measures"],drift=-1.)
    for k in ("lr","batch","steps","inputs","gru","previous","parameters","control","threshold",
              "training_seed","panels","course","software","lens"):
        record[k]=config[k]
    t["gatehouse_settings"].append(record)
    if not (p/"fit.json").exists():return
    lesson=read(p/"fit.json")
    assert lesson["setup"]==mark and lesson["digest"]==digest(p/"contacts.npz")
    assert set(lesson["arms"])==set(c.ARMS)
    for arm,d in lesson["arms"].items():
        trace=d["trace"]
        assert len(trace)==(0 if arm in ("actual","gru") else c.STEPS)
        t["gatehouse_fits"].append(dict(**key,arm=arm,updates=len(trace),seconds=d["seconds"],
             before=d["before"],after=d["after"],packet=lesson["digest"],fit=digest(p/"fit.json")))
        for j,(k,loss,norm,correct,ticks) in enumerate(trace,1):
            assert k==j and math.isfinite(loss) and math.isfinite(norm)
            t["gatehouse_steps"].append(dict(**key,arm=arm,step=k,loss=loss,norm=norm,hits=correct,pieces=ticks))
    f=p/"result.json"
    if not f.exists():return
    out=read(f)
    assert out["check"]==digest(p/"check.json")and out["fit"]==digest(p/"fit.json")and out["setup"]==mark
    record.update(available=1,result=digest(f),drift=out["drift"],verified=out["verified"])
    if (p/"restart.json").exists():
        assert read(p/"restart.json")==dict(result=digest(f),setup=mark)
        record.update(replay=1,proof=digest(p/"restart.json"))
    deck=list(c.panels())
    results=[]
    for k,s in enumerate(out["decisions"]):
        n=s["n"]
        assert k==n*2+s["layout"]
        panel,group,y,text=deck[n]
        assert (s["panel"],s["group"],s["want"],s["wording"])==(panel,group,y,c.signature(text))
        row=dict(**key,**{q:s[q]for q in ("n","panel","group","want","layout","wording","sensed","seen","signal","pieces")})
        for arm in c.ARMS:
            selected,volts=s["values"][arm]
            assert selected in (-1,0,1,2)
            if selected<0:
                assert not volts and not s["seen"]
                volts=[0.,0.,0.]
            else:
                assert abs(sum(volts)-1)<1e-6 and min(volts)>=0
                assert selected==(volts.index(max(volts))if max(volts)>=config["threshold"]else 2)
            row[arm]=selected
            for j,v in enumerate(volts):row[arm+str(j)]=v
        results.append(row)
    assert len(results)==2*len(deck)
    for k in (0,1):write("gatehouse_%s%d_view%d"%(a,i,k),results[k::2])
    for arm in c.ARMS:
        orig="gru"if arm.startswith("g")else "actual"
        for name in sorted(set(z["panel"]for z in results)|{"fresh","prior"}):
            selected=[z for z in results if (z["panel"]==name
                  or (name=="fresh"and z["panel"].startswith("fresh_"))
                  or (name=="prior"and z["panel"]!="desk" and not z["panel"].startswith("fresh_")))]
            t["gatehouse_panel"].append(panel_score(selected,dict(**key,panel=name),arm,orig))
    table={(r["arm"],r["panel"]):r for r in t["gatehouse_panel"]if r["actor"]==a and r["seed"]==i}
    for pre in ("","g"):
        orig="gru"if pre else "actual"
        new=pre+"lesson"
        older=list(c.old.prior.PANELS)+["order","extra","prior"]
        retention=int(all(table[new,q]["hits"]+.02*table[new,q]["n"]>=table[orig,q]["hits"]for q in older))
        brief=table[new,"desk"]
        fresh=table[new,"fresh"]
        prior=table[new,"prior"]
        passed=int(bool(record["replay"]and brief["hits"]>=20 and brief["distinct"]>=17 and fresh["intact"]>=24
            and not fresh["forbidden"]and not prior["harms"]and retention
            and fresh["intact"]>=table[pre+"refresh","fresh"]["intact"]
            and fresh["intact"]>table[pre+"sham","fresh"]["intact"]))
        row=dict(**key,arm=new,earlier=table[orig,"desk"]["hits"],desk=brief["hits"],distinct=brief["distinct"],
                 before=table[orig,"fresh"]["intact"],complete=fresh["intact"],
                 refresh=table[pre+"refresh","fresh"]["intact"],sham=table[pre+"sham","fresh"]["intact"],
                 wrong=fresh["wrong"],forbidden=fresh["forbidden"],new_risk=prior["harms"],
                 preserved=retention,replay=record["replay"],passed=passed)
        t["gatehouse_gate"].append(row)
        print(a,i,new,*list(row.values())[3:])


def verify_input(h,a,i,get):
    """Reproduce the comparison pack's additional builder receipts in this process."""
    if a!="bareequalres":
        return visit.configuration(h,a,i,get)
    from unittest.mock import patch
    with patch.object(base,"stages",alternate.stages):
        return visit.configuration(h,a,i,get)


def emit():
    assert not sys.flags.optimize
    t=defaultdict(list)
    available=False
    for i in (1,2,3):
        for a in l.FAMILIES:
            packaged(a,i,t)
            fit(a,i,t)
            root=visit.folder(ROOT,a,i)
            if (root/"pack.json").is_file():
                sample=read(root/"pack.json")
                assert sample["actor"]==digest(root/"actor.npz")
                t["gatehouse_actors"].append(dict(family=a,seed=i,**sample))
                available|=visit.file(root,0).is_file()
    for key,items in t.items():
        if key=="gatehouse_steps":
            for j,start in enumerate(range(0,len(items),4600),1):
                write(key+"_%02d"%j,items[start:start+4600])
        else:write(key,items)
    if available:
        from types import SimpleNamespace
        interface=SimpleNamespace(**{**vars(visit),"configuration":verify_input})
        desk.emit(interface,"gatehousevisit")


if __name__=="__main__":
    emit()
