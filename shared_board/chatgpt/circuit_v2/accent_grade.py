"""ACCENT. Count paired trials from numerical flags. 'test' requires no torch or voices."""
from pathlib import Path
from collections import defaultdict
import csv,sys,json,hashlib,itertools
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report

DIMS=("seed","family","arm","deck","view")
VIEWS=("silent","heard","other","only","otheronly")
ARMS=("text","envelope","speech","shuffle")
WORDS=5832
STRIDE=9*24
FEATURES=("ok","positive","early","stuck","motion","press","reached","touched",
          "settled","toward","wrong","release")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def summary(key,raw):
    v=np.frombuffer(raw,dtype="<u2").astype(int)
    assert len(v)==WORDS and v.max()<4096
    z={name:((v>>j)&1).astype(bool)for j,name in enumerate(FEATURES)}
    p=z["positive"]
    yes=z["ok"]
    assert p.sum()==3888 and np.all(p.reshape(-1,6)==[True,True,True,True,False,False])
    assert np.all(yes[~p]==~(z["motion"]|z["press"])[~p])
    assert not np.any(yes&(z["early"]|z["stuck"]|z["wrong"]))
    assert not np.any(yes&p&~(z["motion"]&z["press"]&z["reached"]&z["touched"]&z["settled"]&z["release"]))
    pos=yes[p]
    r=dict(zip(DIMS,key))
    r.update(choices=len(pos),hits=int(pos.sum()),both=int(pos.reshape(-1,2).all(1).sum()),
             both_goals=int(pos.reshape(-1,4).all(1).sum()),full=int(pos.reshape(-1,16).all(1).sum()),
             quiet=int(yes[~p].sum()),wait_press=int(z["press"][~p].sum()),
             wait_motion=int(z["motion"][~p].sum()),early=int(z["early"].sum()),
             stuck=int(z["stuck"].sum()),first=int((z["toward"]&p).sum()),
             later_loss=int((z["toward"]&~yes&p).sum()),salvage=int((~z["toward"]&yes&p).sum()),
             missing=int((~z["press"]&p).sum()),wrong=int((z["wrong"]&p).sum()),
             reached=int((z["reached"]&p).sum()),release=int((z["release"]&p).sum()),
             touched=int((z["touched"]&p).sum()),fingerprint=digest(raw))
    r["hand"]=int(r["hits"]*10>=9*3888 and r["both"]*5>=4*1944 and r["quiet"]*100>=99*1944
                  and r["early"]==r["stuck"]==0)
    assert r["first"]+r["salvage"]-r["later_loss"]==r["hits"]
    return r


def grade(rows):
    stats={key:summary(key,v)for key,v in rows.items()}
    comparisons=[];decision=[]
    for i,kind in sorted(set(k[:2]for k in rows)):
        get=lambda arm,deck="new":(i,kind,arm,deck,"silent")
        assert set(k[2:]for k in rows if k[:2]==(i,kind))==set(itertools.product(ARMS,("old","new"),VIEWS))
        speech=stats[get("speech")]
        text=stats[get("text")]
        gate=1
        for competitor in ("text","shuffle","envelope"):
            for deck in ("new","old"):
                a,b=get(competitor,deck),get("speech",deck)
                take=lambda key:(np.frombuffer(rows[key],dtype="<u2").reshape(-1,6)[:,:4].reshape(-1)&1).astype(bool)
                old,new=take(a),take(b)
                pergroup=(new.astype(int)-old.astype(int)).reshape(-1,16).sum(1)
                gain=int(new.sum())-int(old.sum())
                target=5 if competitor!="envelope"else 2
                comparisons.append(dict(seed=i,family=kind,rival=competitor,deck=deck,
                    repair=int((~old&new).sum()),spoil=int((old&~new).sum()),delta=gain,
                    better=int((pergroup>0).sum()),worse=int((pergroup<0).sum()),
                    tied=int((pergroup==0).sum()),needed=target))
                if deck=="new":gate &= gain*100>=target*3888
        keep=stats[get("speech","old")]["hits"]-stats[get("text","old")]["hits"]
        safe=all(stats[get("speech",d)][col]<=stats[get("text",d)][col]
                 for d in ("old","new")for col in ("wait_press","stuck"))
        decision.append(dict(seed=i,family=kind,hits=speech["hits"],plain=text["hits"],
             control=gate,keep=keep,noextra=int(safe),hand=speech["hand"],
             useful=int(gate and safe and keep*100>=-2*3888)))
    return dict(summary=list(stats.values()),paired=comparisons,decision=decision)


def output(name,values):
    for j in range(0,len(values),500):report.output(f"accent_{name}_{1+j//500:03}.csv",values[j:j+500])


def emit():
    import accent_run as t
    home=report.DATA
    counts=[]; rows={};pieces=[]
    root=home/"v2accent"
    bank=t.s.load(root)
    feat=t.read(root/"features.json")
    assert len(feat["lengths"])==48
    for i in (1,2,3):
        for family in ("rc","gru"):
            folders=[t.location(home,i,family,arm)for arm in ARMS]
            if not all((d/"repeat.json").exists()for d in folders):continue
            same=[]
            for d in folders:
                arm=d.name
                pre,fit,exam,again=[t.read(d/(k+".json"))for k in ("pre","fit","exam","repeat")]
                cfg=fit["settings"]
                assert cfg==pre["settings"]==exam["settings"]==again["settings"]
                assert cfg["seed"]==i and cfg["family"]==family and cfg["lesson"]==arm
                assert cfg["code"]==t.scripts()and t.s.stamp(bank)==cfg["voice"]
                assert fit["at"]==len(fit["log"])==2400 and pre["log"]==fit["log"][:110]
                assert fit["restart"]==10 and pre["allow"]and pre["projection"]<=7200
                assert exam["proof"]==again["proof"] and exam["model"]==again["model"]
                same.append((cfg["initial"],cfg["decks"],[b["inputs"]for b in fit["log"]if "inputs"in b]))
                checkpoints=[]
                for j in (100,2400):
                    snap=t.read(d/f"step{j}.json")
                    assert snap["file"]==t.sha(d/f"step{j}.pt") and snap["settings"]==cfg
                    assert snap["model"]==fit["log"][j-1]["model"]and snap["trace"]==t.digest(fit["log"][:j])
                    checkpoints.append(snap["file"])
                assert exam["model"]==snap["model"]
                counts.append(dict(seed=i,family=family,arm=arm,
                    initial=cfg["initial"],final=snap["model"],pilot=t.sha(d/"pre.json"),
                    timing=round(pre["projection"],4),forward=round(fit["seconds"],4),
                    seconds=round(sum(v["elapsed"]for v in (pre,fit,exam,again)),4),
                    first=1,last=2400,checked=10,step100=checkpoints[0],step2400=checkpoints[1],
                    exam=t.sha(d/"exam.json"),repeat=t.sha(d/"repeat.json"),voice=cfg["voice"],
                    duplicate=feat["repeat"],code=t.digest(cfg["code"]),training=t.digest(same[-1]),
                    held=cfg["decks"]["new"],size=cfg["count"],state=cfg["state"]))
                for deck,view in itertools.product(("old","new"),VIEWS):
                    key=(i,family,arm,deck,view)
                    raw=bytes.fromhex(exam["proof"][deck+"_"+view]["flags"])
                    rows[key]=raw
                    for j in range(0,WORDS,STRIDE):
                        pieces.append(dict(**dict(zip(DIMS,key)),at=j,bits="b"+raw[2*j:2*(j+STRIDE)].hex()))
            assert all(m==same[0]for m in same)
    assert counts
    measures=grade(rows)
    for k,v in dict(**measures,fits=counts,trials=pieces).items():output(k,v)


def table(name):
    paths=sorted((Path(__file__).resolve().parent/"metrics").glob("accent_"+name+"_???.csv"))
    rows=[]
    for j,p in enumerate(paths,1):
        with p.open(encoding="utf-8-sig",newline="")as f:part=list(csv.DictReader(f))
        assert p.name==f"accent_{name}_{j:03}.csv"and 0<len(part)<=500 and (j==len(paths)or len(part)==500)
        rows+=part
    return rows


def test():
    stored=defaultdict(bytearray)
    for r in table("trials"):
        k=(int(r["seed"]),*(r[f]for f in DIMS[1:]))
        assert r["bits"].startswith("b")and len(r["bits"])==1+4*STRIDE
        assert len(stored[k])==2*int(r["at"])
        stored[k].extend(bytes.fromhex(r["bits"][1:]))
    assert stored
    fits=table("fits")
    assert len(fits)*10==len(stored)
    for m in fits:
        assert int(m["checked"])==10 and int(m["last"])==2400
        assert len({r["training"]for r in fits if (r["seed"],r["family"])==(m["seed"],m["family"])})==1
    res=grade(stored)
    for k,v in res.items():
        assert [{f:str(x)for f,x in r.items()}for r in v]==table(k)
    for r in res["decision"]:print("ACCENT",*r.values())
    print("ACCENT",len(fits),"verified paired readings",len(stored)*WORDS)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["emit"]:emit()
    elif sys.argv[1:]==["test"]:test()
    else:raise ValueError(sys.argv[1:])
