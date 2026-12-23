"""GATEHOUSER. Same panel scoring. Keep mixed, protected and mismatched arms."""
from collections import defaultdict
from pathlib import Path
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gatehouse_scores import read,write,digest,ROOT,panel_score
import gatehouser_run as run
from gatehouse_run import c


def fit(a,i,t):
    p=run.folder(ROOT,a,i)
    if not (p/"settings.json").exists():return
    config=read(p/"settings.json")
    key=dict(actor=a,seed=i)
    mark=digest(p/"settings.json")
    assert config["runner"]==digest(Path(run.__file__))
    assert config["temp"]==2. and config["penalty"]==4.
    assert config["course"]==run.pre.SCHEDULE[i-1] and config["panels"]==run.pre.PANEL
    assert all(digest(Path(__file__).with_name(k+".py"))==v for k,v in config["files"].items())
    check=read(p/"check.json")
    record=dict(**key,settings=mark,available=0,replay=0,rendered=check["rendered"],cases=check["cases"],
                practice=check["count"],readback=check["measures"],drift=-1.,runner=config["runner"],temp=config["temp"],penalty=config["penalty"])
    for k in ("lr","batch","steps","inputs","gru","prior","parameters","control","threshold",
              "training_seed","panels","course","version","lens"):
        record[k]=config[k]
    t["gatehouser_settings"].append(record)
    if not (p/"fit.json").exists():return
    lesson=read(p/"fit.json")
    assert lesson["setup"]==mark and lesson["digest"]==digest(p/"contacts.npz")
    assert set(lesson["arms"])==set(run.ARMS)
    for arm,d in lesson["arms"].items():
        trace=d["trace"]
        assert len(trace)==(0 if arm in ("actual","gru") else c.STEPS)
        t["gatehouser_fits"].append(dict(**key,arm=arm,updates=len(trace),seconds=d["seconds"],
             before=d["before"],after=d["after"],packet=lesson["digest"],fit=digest(p/"fit.json")))
        for j,(k,loss,norm,correct,ticks,*parts) in enumerate(trace,1):
            assert k==j and math.isfinite(loss) and math.isfinite(norm)
            t["gatehouser_steps"].append(dict(**key,arm=arm,step=k,loss=loss,norm=norm,hits=correct,pieces=ticks,
                  original=parts[0]if parts else loss,divergence=parts[1]if parts else 0.))
    f=p/"result.json"
    if not f.exists():return
    out=read(f)
    assert out["check"]==digest(p/"check.json")and out["fit"]==digest(p/"fit.json")and out["setup"]==mark
    record.update(available=1,result=digest(f),drift=out["drift"],verified=out["verified"])
    if (p/"restart.json").exists():
        ref=""
        if i==1:
            earlier=run.pre.folder(ROOT,a,i)
            ref=digest(earlier/"result.json")
            compare=read(earlier/"fit.json")
            for name in run.ORIGINAL:
                assert compare["arms"][name]["after"]==lesson["arms"][name]["after"]
        assert read(p/"restart.json")==dict(result=digest(f),setup=mark,reference=ref)
        record.update(replay=1,proof=digest(p/"restart.json"))
    deck=list(c.panels())
    results=[]
    for k,s in enumerate(out["decisions"]):
        n=s["n"]
        assert k==n*2+s["layout"]
        panel,group,y,text=deck[n]
        assert (s["panel"],s["group"],s["want"],s["wording"])==(panel,group,y,c.signature(text))
        row=dict(**key,**{q:s[q]for q in ("n","panel","group","want","layout","wording","sensed","seen","signal","pieces")})
        for arm in run.ARMS:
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
    for k in (0,1):write("gatehouser_%s%d_view%d"%(a,i,k),results[k::2])
    for arm in run.ARMS:
        orig="gru"if arm.startswith("g")else "actual"
        for name in sorted(set(z["panel"]for z in results)|{"fresh","prior"}):
            selected=[z for z in results if (z["panel"]==name
                  or (name=="fresh"and z["panel"].startswith("fresh_"))
                  or (name=="prior"and z["panel"]!="desk" and not z["panel"].startswith("fresh_")))]
            t["gatehouser_panel"].append(panel_score(selected,dict(**key,panel=name),arm,orig))
    table={(r["arm"],r["panel"]):r for r in t["gatehouser_panel"]if r["actor"]==a and r["seed"]==i}
    for pre in ("","g"):
        orig="gru"if pre else "actual"
        new=pre+"anchor"
        older=list(c.old.prior.PANELS)+["order","extra","prior"]
        retention=int(all(table[new,q]["hits"]+.02*table[new,q]["n"]>=table[orig,q]["hits"]for q in older))
        brief=table[new,"desk"]
        fresh=table[new,"fresh"]
        prior=table[new,"prior"]
        passed=int(bool(record["replay"]and brief["hits"]>=20 and brief["distinct"]>=17 and fresh["intact"]>=24
            and not fresh["forbidden"]and not prior["harms"]and retention
            and fresh["intact"]>=table[pre+"refresh","fresh"]["intact"]
            and fresh["intact"]>table[pre+"sham","fresh"]["intact"]
            and fresh["intact"]>=table[pre+"lesson","fresh"]["intact"]
            and prior["harms"]<min(table[pre+k,"prior"]["harms"]for k in ("lesson","other"))))
        row=dict(**key,arm=new,earlier=table[orig,"desk"]["hits"],desk=brief["hits"],distinct=brief["distinct"],
                 before=table[orig,"fresh"]["intact"],complete=fresh["intact"],
                 refresh=table[pre+"refresh","fresh"]["intact"],sham=table[pre+"sham","fresh"]["intact"],
                 wrong=fresh["wrong"],forbidden=fresh["forbidden"],new_risk=prior["harms"],
                 mixed=table[pre+"lesson","fresh"]["intact"],mixed_risk=table[pre+"lesson","prior"]["harms"],
                 other_risk=table[pre+"other","prior"]["harms"],preserved=retention,replay=record["replay"],passed=passed)
        t["gatehouser_gate"].append(row)
        print(a,i,new,*list(row.values())[3:])


def emit():
    parts=defaultdict(list)
    for i in (1,2,3):
        for a in run.FAMILY:
            fit(a,i,parts)
    for name,items in parts.items():
        if name.endswith("_steps"):
            for j,start in enumerate(range(0,len(items),3500),1):
                write(name+"_%02d"%j,items[start:start+3500])
        else:write(name,items)


if __name__=="__main__":emit()
