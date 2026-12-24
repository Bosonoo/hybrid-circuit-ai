"""Verify identical actions on restart, then recount the two opposite histories."""
from pathlib import Path
from collections import defaultdict
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from test_estuaryr_public import group
from hashlib import sha256
import estuaryr_run as m


def file(p):return sha256(p.read_bytes()).hexdigest()


def get(p):return report.read(p),report.FILES[p.as_posix()]


def readout(t,stamp,k,r):
    rows=[]
    for key,a in r.items():
        assert len(a)==(256 if key in ("truth","layout","margin","previous")else
           64 if key=="start"else 2)
    for j in range(128):
        pos=[j*2,j*2+1]
        assert (r["truth"][j*2]==r["truth"][j*2+1])==k.startswith("near_")
        assert r["layout"][j*2]==r["layout"][j*2+1]
        tests=[(i,q)for i in pos for q in range(2)]
        def mask(fn):
            return sum(int(fn(i,q))<<a for a,(i,q)in enumerate(tests))
        def goal(i,q):return r["truth"][i]^r["layout"][i]^q
        def total(key):return sum(int(r[key][q][i])for i,q in tests)
        prior=sum(int(r["previous"][i])<<a for a,i in enumerate(pos))
        pressure=mask(lambda i,q:r["choose"][q][i]==goal(i,q))
        proper=mask(lambda i,q:r["valid"][q][i])
        pressed=mask(lambda i,q:r["hit"][q][i]==goal(i,q))&proper
        for i in pos:
            score=r["margin"][i]
            assert math.isfinite(score)
            for q in (0,1):
                assert r["choose"][q][i]==(goal(i,q)if score>0 else 1-goal(i,q)if score<0 else 0)
        z=dict(**stamp,trial=k,j=j,started=prior,chosen=pressure,valid=proper,actions=pressed,
           prior=int(prior==3),proposed=int(pressure==15),ok=int(pressed==proper==15 and prior==3),
           revert=int(pressed==0 and proper==15 and prior==3),
           current=pressed.bit_count(),opposite=proper.bit_count()-pressed.bit_count(),
           reached=proper.bit_count(),stuck=total("held"),leaks=total("quiet"),
           guard=total("prior"),released=total("release"),
           low=round(min(r["margin"][i]for i in pos)*1000000),
           high=round(max(r["margin"][i]for i in pos)*1000000))
        rows.append(z)
    t["items"].extend(rows)


def collect():
    t=defaultdict(list)
    t["impulse"]=m.e.impulse()
    deck=m.cards()[-1]
    for i in range(1,4):
        for arm in ("signed","gru"):
            home=Path(f"v2estuaryr{arm}{i}")
            origin=Path(f"v2signpostr{arm}{i}")
            if not(report.DATA/home/"base"/"replay.json").is_file():continue
            for name in m.KEY:
                p=home/name
                x,first=get(p/"exam.json")
                y,second=get(p/"replay.json")
                item=x["proof"]
                assert item==y["proof"]and item["method"]==name
                z=item["config"]
                assert z["method"]==m.method()and z["seed"]==i and z["arm"]==arm
                assert z["impulse"]==t["impulse"]and z["grid"]==list(m.DEPTH)
                assert get(origin/"settings.json")[1]==z["settings"]
                base,id0=get(origin/"result.json")
                assert id0==z["fit"]and base["parameters"]==z["owner"]
                tag=dict(seed=i,model=arm,rule=name)
                parity=0
                for scene,v in item["baseline"].items():
                    q,seal=get(origin/("contrast_new_"+scene+".json"))
                    assert q["evidence"]==v["before"]and v["source"]==seal
                    parity+=int(v["before"]==v["actual"])
                    t["legacy"].append(dict(**tag,scene=scene,**v))
                if name=="base":assert parity==2
                study=item["study"]
                assert study["deck"]==deck
                for slot,rec in study["files"].items():
                    assert file(report.DATA/p/(slot+".npz"))==rec["file"]
                    t["continuity"].append(dict(**tag,slot=slot,**rec))
                assert len(study["files"])==7
                for key,entry in study["events"].items():
                    t["writes"].append(dict(**tag,step=key,**entry))
                for col in ("gates","admit","opposed","altered","overflow"):
                    assert sum(x[col]for x in study["events"].values())==study[col]
                assert len(study["events"])==104
                together=dict(study["probes"])
                together.update({"near_"+k:v for k,v in study["neighbour"].items()})
                for key,result in together.items():
                    t["records"].append(dict(**tag,trial=key,start=result["start"],
                        left=result["tapes"][0],right=result["tapes"][1],result=m.r.signature(result)))
                    readout(t,tag,key,result)
                t["runs"].append(dict(**tag,exam=first,replay=second,levels=item["memory"],parity=parity,
                     source=m.r.signature(z["method"]),net=z["owner"],parent=id0,deck=deck,
                     events=m.r.signature(study["events"]),states=m.r.signature(study["files"]),
                     clipped=study["clipped"],operations=study["operations"],seconds=x["seconds"],restart=y["seconds"],
                     **{k:study[k]for k in ("gates","admit","opposed","altered","overflow")}))
    group(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():
        n=1250 if k=="writes"else 2400
        for j in range(0,len(v),n):report.output("estuaryr_%s_%03d.csv"%(k,j//n+1),v[j:j+n])
    print("ESTUARYR",len(t["runs"]),len(t["items"]),t["decision"])


if __name__=="__main__":emit()
