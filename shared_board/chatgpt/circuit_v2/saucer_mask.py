"""Make unique masked synthetic dialogue cards with a common score for common histories."""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teatime_mask as prior
from teatime_mask import verified,cases,sha,pin,ROLES,deck

ARMS=("early","raw_early","raw_later")


def histories(d,src,arms,tag):
    books,profiles={}, {}
    for a in arms:
        phase=tag(a)
        cfg=json.loads((d/(phase+".json")).read_bytes())
        assert cfg["seed"]==src["seed"] and cfg["deck"]==cases.audit()
        profiles[a]=cfg
        for j,prompts in enumerate(deck()):
            u,v=[verified(d/f"{a}_{j}_{p}.json")for p in ("exam","repeat")]
            r=u["proof"]
            assert r==v["proof"] and (r["arm"],r["j"],r["cfg"])==(a,j,pin(cfg))
            assert sha(d/f"{a}_{j}_state.pt")==r["saved"]
            if j%2:assert r["log"][:3]==books[a,j-1][0]["proof"]["log"][:3]
            books[a,j]=u,v
            prev=None
            for k,(text,z)in enumerate(zip(prompts,r["log"],strict=True)):
                assert z["before"]==prev and z["query"]==pin(text)
                prev=z["reply"]["state"]
    return profiles,books


def collect(h,i,series,arms,label,code,check):
    base,original,_,known,first=prior.gather(h,i)
    if code=="saucer":
        from teacup_mask import gather as bypass
        *_,fresh,more=bypass(h,i)
        assert not known.keys()&fresh.keys()
        n=len(known)
        known.update({key:n+v for key,v in fresh.items()})
        first=pin((first,more))
    d=h/series/str(i)
    assert d.resolve()==d and all(not(p/".git").exists() for p in (d,*d.parents))
    profiles,books=histories(d,base,arms,label)
    check(base,profiles,books,original)
    tags={}
    items={}
    for (a,j),(u,_)in books.items():
        prefix=[]
        for k,(text,z)in enumerate(zip(deck()[j],u["proof"]["log"],strict=True)):
            answer=z["reply"]["text"]
            key="none"
            if answer.strip()and ROLES[k]!="quiet":
                card=dict(before=prefix.copy(),request=text,response=answer)
                key=pin(card)
                if key not in known:assert items.setdefault(key,card)==card
            tags[a,j,k]=key
            prefix.append((text,answer))
    order=sorted(items,key=lambda x:pin((i,code,x)))
    ranks={k:j for j,k in enumerate(order,1)}
    raw="".join(json.dumps(dict(id=ranks[k],**items[k]),ensure_ascii=True)+"\n"for k in order).encode("ascii")
    p=d/"cards.jsonl"
    assert p.resolve()==p
    if not p.exists():
        with p.open("xb")as f:f.write(raw)
    assert p.read_bytes()==raw
    return profiles,books,tags,known,first,ranks,sha(p)


def check(base,profiles,books,original):
    for a,c in profiles.items():
        assert c["pack"]!=base["pack"]if a!="raw_later"else c["pack"]==base["pack"]
        assert c["source"]==sha(Path(__file__).with_name("saucer_run.py"))
        assert c["layer"]==sha(Path(__file__).with_name("teacup_run.py"))
        assert c["direct"]==base["direct"]and c["reference"]==pin(base)
        if a.startswith("raw_"):
            for j in range(16):
                rr=books[a,j][0]["proof"]["log"]
                assert all(t["base"]==t["raw"]for t in rr)
                prev=(books["early",j]if a=="raw_early"else original["direct",j])[0]["proof"]["log"][0]
                assert rr[0]["base"][0]==prev["base"][0]
    assert profiles["early"]==profiles["raw_early"]


def gather(h,i):
    return collect(h,i,"v2saucer30",ARMS,lambda a:"returning"if a=="raw_later"else"opening","saucer",check)


if __name__=="__main__":
    i=int(sys.argv[2])
    *_,indices,signature=gather(Path(sys.argv[1]),i)
    print("SAUCER",i,len(indices),signature)
