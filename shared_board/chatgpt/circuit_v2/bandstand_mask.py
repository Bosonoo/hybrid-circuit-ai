"""BANDSTAND. Verify the complete private replay before unmasking outcomes."""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bandstand_run import (model,folder,read,sha,pack,code,pin,DECK,check,cases,SETS)
from bandstand_cases import SCENES,play
from loom_counts import rows
from counterpage_data import verified,depth,BITS


def digest(h,i):
    d=folder(h,i)
    rec=read(d/"sealed.json")
    hdr=rec["profile"]
    body=d/"desk.pt"
    assert body.resolve()==body and body.stat().st_size==rec["bytes"]and sha(body)==rec["sha"]
    z=read(d/"check.json")
    assert hdr["seed"]==z["seed"]==i and hdr["deck"]==z["cases"]==check(i)==DECK
    assert z["code"]==code()and hdr["code"]==pack.code()and z["package"]==rec["sha"]
    assert z["parent"]==z["model"]==hdr["model"]and z["source"]==hdr["source"]
    assert z["count"]==hdr["count"]==model.COUNT
    v,=[k for k in rows("models","streetcar")if k["seed"]==i]
    assert v["pack"]==hdr["origin"]and v["atlas"]==z["ref"]
    r,=[k for k in rows("runs","longkeel")if k["seed"]==i and k["arm"]=="twelve"]
    # In the original private pack 'exam' names the final Last Apart reader.
    # 'source' hashes the full Twelve replay. Check both distinct links.
    pointer,=[k for k in rows("runs","sparekeyr")if k["seed"]==i and k["arm"]==pack.RULE]
    assert pointer["exam"]==hdr["exam"]
    assert r["model"]==z["model"]and r["exam"]==hdr["source"]
    assert pack.trace.confirm(h,"longkeel",i,"twelve")[0]==r
    training,=[k for k in rows("fits","longkeel")if k["seed"]==i and k["arm"]=="twelve"]
    assert training["final"]==hdr["snapshot"]
    m=dict(seed=i,pack=rec["sha"],source=z["source"],count=z["count"],model=z["model"],
           origin=v["pack"],trained=hdr["snapshot"],exam=r["exam"],reader=pointer["exam"],deck=DECK,visible=z["lens_words"],
           correct=z["lens_correct"],live=44965,isolation=z["isolation"],check=sha(d/"check.json"),
           scripts=pin(code()),atlas=z["ref"])
    return d,z,m


def evidence(bag,panel,j,task):
    d,stamp,m=bag
    a,b=[d/f"{panel}_{key}{j}.json"for key in ("exam","repeat")]
    assert a.resolve()==a and b.resolve()==b
    x,y=read(a),read(b)
    p=x["proof"]
    assert p==y["proof"]and x["digest"]==y["digest"]==pin(p)
    assert p["identity"]==stamp and p["index"]==j and p["panel"]==panel and p["task"]==pin(task)
    assert 1<=len(p["turns"])<=len(p["control"])==len(task["turns"])
    clock=dict(seed=m["seed"],panel=panel,j=j,first=sha(a),repeat=sha(b),data=pin(p),
               ms=round(1000*x["seconds"]),again=round(1000*y["seconds"]))
    return p,clock


def card(panel,j,text):
    q=play(panel[4:-1])[j]
    tool,person,place=q["role"]
    return dict(tool=tool,person=person,place=place,purpose=q["aim"],story=text)


def matched(bag,grades):
    i=bag[-1]["seed"]
    known={};fresh={}
    track={}
    origin={(r["panel"],r["j"]):r for r in rows("stories","longkeel")
            if r["seed"]==i and r["family"]=="study"and r["arm"]=="twelve"}
    for panel in SCENES:
        p=panel[4:-1]
        if p=="cancel":continue
        for j,t in enumerate(cases(i,panel)):
            v,_=evidence(bag,panel,j,t)
            n=t["index"]
            q=play(p)[n]
            rec=origin[p,n]
            assert rec["prompt"]==pin(q)
            assert [z[1]for z in t["turns"]]==[q["start"],q["ask"],q["later"]]
            mark=grades[i,"twelve",p,n]
            assert mark["card"]==rec["card"]
            rating="".join(map(str,[mark[k]for k in BITS]))
            track[panel,j]=(rec["signature"],mark["complete"],rating)
            for text in (v["control"][1]["text"],v["turns"][1]["send"]if len(v["turns"])>1 else ""):
                if not text:continue
                item=card(panel,n,text)
                signature=pin(item)
                if signature==rec["signature"]:
                    assert known.setdefault(signature,rating)==rating
                else:
                    # Include the original prompt in the key for a new judgement.
                    key=pin((q["ask"],item))
                    assert fresh.setdefault(key,item)==item
    return known,fresh,track


def mask(bag,grades,save=False):
    i=bag[-1]["seed"]
    known,fresh,track=matched(bag,grades)
    keys=sorted(fresh,key=lambda k:pin(["bandstand",i,k]))
    ids={x:j for j,x in enumerate(keys,1)}
    data="".join(json.dumps(dict(id=ids[k],**fresh[k]),ensure_ascii=False)+"\n"for k in keys).encode()
    dest=bag[0]/"cards.jsonl"
    assert dest==dest.resolve()
    if save and not dest.exists():
        with dest.open("xb")as f:f.write(data)
    assert dest.read_bytes()==data
    print("BANDSTAND",i,len(ids),"new cards",sha(dest),flush=True)
    return known,ids,track,sha(dest)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home=Path(sys.argv[1])
    grades=verified(depth,"longkeel")
    for k in (1,2,3):
        d=folder(home,k)
        if all((d/f"{p}_{r}{j}.json").is_file()for p in SETS for j in range(len(cases(k,p)))for r in ("exam","repeat")):
            mask(digest(home,k),grades,True)
