"""Rebuild both surfaces from recorded edges without supplying any target."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pad_cases import SALT,examples,WAITS
import report

# Fixed contract in contract.py, guarded by test_pad_launch.
KEYS=(40,37,41)


def move(z,k,drop):
    if k==40 and z<2:
        return z if drop else 1-z
    if k==37 and z<2:
        return z+2
    if k==41 and z>=2:
        return z-2
    return z


def label(start,dest,answer,text,wrong,opened,z,end):
    achieved=z==dest+2 and not opened
    return dict(selected=achieved,late=start!=dest+2 and achieved,
                exact=end and achieved and not wrong and text[dest]==answer and not text[1-dest],
                accepted=end,wrong=wrong>0,wrong_edges=wrong,opened=opened,other_field=bool(text[1-dest]),
                literal=text[dest]==answer,untouched=not text[1],size=sum(map(len,text)))


def fast(traces,start,dest,answer,mode,codec):
    z=start
    dropped=False
    ink=["",""]
    ended=opened=False
    wrong=0
    assert 1<=len(traces)<=48
    for i,(symbol,where,v) in enumerate(traces):
        assert where==z and 0<=symbol<4096 and 0<=v<=1
        if symbol in (4,5,6):
            if v<.65:
                assert i+1==len(traces)
                break
            k=KEYS[symbol-4]
            d=(mode=="miss" and k==40 and z<2 and not dropped)
            z=move(z,k,d)
            opened|=k==37 and where<2 and z!=dest+2
            dropped|=d
        elif symbol>=8:
            text=codec.decode([symbol-8])
            if not text or any(not 32<=ord(t)<=126 for t in text):
                assert i+1==len(traces)
                break
            wrong+=(z!=dest+2)*len(text)
            if z>=2:
                ink[z-2]+=text
        else:
            ended=symbol==3
            assert i+1==len(traces)
            break
    return label(start,dest,answer,ink,wrong,opened,z,ended)


def physical(r,start,dest,answer,mode):
    assert r["start"]==start and 0<r["ticks"]<=260
    assert len(r["levels"])==64 and not r["stuck"]
    wrong=sum(k not in KEYS and z!=dest+2 for t,k,z,c in r["attempts"])
    assert all(i<j for (i,*_),(j,*_) in zip(r["attempts"],r["attempts"][1:]))
    opened=dropped=False
    z=start
    text=["",""]
    raw={t:(k,q,v) for t,k,q,v in r["attempts"]}
    last=-1
    for t,k,q,y,c,d in r["events"]:
        assert last<t<r["ticks"] and q==z and (k,q,c)==raw[t]
        assert d==(mode=="miss" and k==40 and z<2 and not dropped)
        last=t
        dropped|=d
        if k in KEYS:
            opened|=k==37 and z<2 and y!=dest+2
            z=move(z,k,d)
        else:
            assert 0<=c<95
            if z>=2:
                text[z-2]+=chr(32+c)
        assert z==y
    assert dropped==r["dropped"] and text==r["text"] and z==r["screen"]
    blocked=r["other"]+r["forbidden"]+r["invalid"]
    ok=r["read"] and r["end"] and not (r["held"] or r["fault"] or blocked)
    result=label(start,dest,answer,text,wrong,opened,z,ok)
    result.update(read=r["read"],fault=r["fault"],held=r["held"],other=r["other"],invalid=r["invalid"],
                  ticks=r["ticks"],proposals=len(raw),applied=len(r["events"]),dropped=dropped,
                  declined=r["forbidden"],effect=dropped and result["exact"],levels=r["levels"])
    result["cause"]=("reading" if not r["read"] else "wrong key" if blocked else "wrong field" if wrong or opened
                     else "location" if not result["selected"] else "writing" if not result["literal"]
                     else "stop" if not ok else "ok")
    return result


def rows(path,codec):
    obj=report.read(path)
    seed,width,n=obj["seed"],obj["width"],obj["pairs"]
    assert n in (4,32) and seed in (1,2,3) and width in ("base","wide")
    assert not obj["updates"] and not obj["os_input"] and obj["salt"]==SALT
    kind=obj.get("model","pad")
    assert kind in ("pad","bookmark","facing","repeatpad","pagebase","scrapbook","dispatch",
                    "dispatchlink","slate","quartz","rebind","bindery")
    assert path.parent.name.startswith("v2backpage" if kind!="pad" else "v2pad")
    model=kind+width+str(seed)
    # Later runs may have been trained in another workspace. Require a
    # unique receipt and the saved weight fingerprint, regardless of width.
    source,=report.DATA.glob("v2workspace*/"+model+".json")
    assert obj["language"]==report.read(source.relative_to(report.DATA))["progress"][-1]["sha256"]
    assert obj["body"]==sha256((report.DATA/f"v2halo{seed}"/"deploy.pt").read_bytes()).hexdigest()
    questions=examples()
    out=[]
    totals=[]
    modes=sorted(set(b["mode"] for b in obj["blocks"]))
    assert set(modes)<={"clean","erased","miss","exchange"}
    for name in modes:
        blocks=[b for b in obj["blocks"] if b["mode"]==name]
        assert [a["block"] for a in blocks]==list(range(n//4))
        high=[]
        waits=[]
        for b in blocks:
            assert not b["guard_failed"] and b["delta"]==0
            assert b["replay"]==(b["block"]==0 and name=="clean")
            j=b["block"]
            assert len(b["rows"])==(48 if not j else 32)
            for i,(r,ctrl) in enumerate(zip(b["rows"],b["fast"],strict=True)):
                hold=i>=32
                idx=4*j+i//8 if not hold else (i-32)//4
                dest=i//4%2 if not hold else 0
                start=i%4
                answer=questions[idx][1] if not hold else "I'll wait."
                val=physical(r,start,dest,answer,name)
                flat=fast(ctrl,start,dest,answer,name,codec)
                row=dict(run=path.parent.name,model=model,seed=seed,mode=name,index=idx,start=start,dest=dest,
                         wait=hold,**val,direct=flat["exact"],choice=flat["selected"],wrong_direct=flat["wrong"])
                out.append(row)
                (waits if hold else high).append(row)
        def total(k):
            return sum(int(r[k]) for r in high)
        m=len(high)
        assert m==n*8 and len(waits)==16
        summary={k:total(k) for k in ("read","selected","late","literal","exact","accepted","wrong","wrong_edges",
            "opened","other_field","fault","held","other","invalid","proposals","applied","dropped","declined",
            "effect","direct","choice","wrong_direct")}
        summary.update(twin=sum(high[i]["exact"] and high[i+4]["exact"] for i in range(m) if i%8<4),
                   wait_exact=sum(r["exact"] for r in waits),wait_no_write=sum(r["untouched"] for r in waits),
                   wait_clean=sum(r["untouched"] and not (r["opened"] or r["wrong"]) for r in waits),
                   wait_held=sum(r["held"] for r in waits),wait_other=sum(r["other"] for r in waits),
                   stopped=sum(b["held_stop"] for b in blocks),guard_fail=sum(b["guard_failed"] for b in blocks),
                   seconds=round(sum(b["seconds"] for b in blocks),3),replay=sum(b["replay"] for b in blocks))
        totals.append(dict(run=path.parent.name,model=model,seed=seed,mode=name,n=m,**summary))
    return out,totals


def retention(summary):
    data={(r["model"],r["mode"]):r for r in summary if r["n"]==256}
    assert len(data)==sum(r["n"]==256 for r in summary)
    pairs=[]
    for (model,mode),now in sorted(data.items()):
        if not model.startswith(("bookmark","facing","repeatpad")):
            continue
        assert mode in ("clean","miss")
        ref=data["pad"+re.search(r"(?:wide|base)[123]$",model)[0],mode]
        gain=now["exact"]-ref["exact"]
        safety=not any(now[s] for s in ("wrong","guard_fail","other","held","wait_held","wait_other"))
        safety=safety and now["wait_clean"]==16
        pairs.append(dict(model=model,seed=now["seed"],mode=mode,previous=ref["exact"],
                     exact=now["exact"],gain=gain,wrong=now["wrong"],prior_wrong=ref["wrong"],
                     read=now["read"],dropping=now["dropped"],safe=safety,preserved=gain>=-.02*256))
    return pairs


def emit():
    paths=sorted(p for p in report.DATA.glob("v2pad*/result.json")
                 if re.fullmatch("v2pad(?:base|wide)(?:pilot|full)[123]",p.parent.name))
    paths+=sorted(p for p in report.DATA.glob("v2backpage*/result.json")
                  if re.fullmatch("v2backpage(?:facing|repeatpad|pagebase|scrapbook|dispatch|dispatchlink|slate|quartz|rebind|bindery)?(?:base|wide)full[123]",p.parent.name))
    if not paths:
        return
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    visits,summary=[],[]
    for f in paths:
        v,x=rows(f.relative_to(report.DATA),codec)
        visits.extend(v)
        summary.extend(x)
    for i in (1,2,3):
        for width in ("base","wide"):
            for name,out in (("pad","pad"),("bookmark","backpage"),("facing","oldfacing"),("repeatpad","oldrepeatpad"),
                             ("pagebase","oldpagebase"),("scrapbook","oldscrapbook"),
                             ("dispatch","olddispatch"),("dispatchlink","olddispatchlink"),
                             ("slate","oldslate"),("quartz","oldquartz"),
                             ("rebind","oldrebind"),("bindery","oldbindery")):
                local=[r for r in visits if r["model"]==name+width+str(i)]
                if local:
                    report.output(out+"_"+width+str(i)+".csv",local)
    comparison=retention(summary)
    if comparison:
        report.output("backpage_retention.csv",comparison)
    report.output("pad_results.csv",summary)
    print("verified",len(summary),"launchers",len(visits),"conditions")
    return summary


if __name__=="__main__":
    emit()
