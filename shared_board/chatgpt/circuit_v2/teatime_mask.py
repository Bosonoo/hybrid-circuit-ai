"""Build unique anonymous contextual cards. Synthetic dialogue remains outside version control."""
from pathlib import Path
import hashlib,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teatime_cases as cases
from teatime_cases import ARMS,ROLES,deck,pin

def sha(p):
    assert p.resolve()==p
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verified(p):
    assert p.resolve()==p
    obj=json.loads(p.read_bytes())
    assert obj["digest"]==pin(obj["proof"]) and 0<obj["seconds"]<3600
    return obj


def gather(h,i):
    assert i in (1,2,3)and h.resolve()==h
    d=h/"v2teatime30"/str(i)
    assert d.resolve()==d and all(not (p/".git").exists()for p in (d,*d.parents))
    cfg=verified(d/"check.json")["proof"]
    assert cases.audit()==cfg["deck"] and cfg["seed"]==i
    assert sha(Path(cases.__file__))==cfg["intake"]
    assert sha(Path(cases.__file__).with_name("teatime_run.py"))==cfg["script"]
    q,labs,content={},{},{}
    for a in ARMS:
        for j,group in enumerate(deck()):
            u,v=[verified(d/f"{a}_{j}_{side}.json")for side in ("exam","repeat")]
            assert u["proof"]==v["proof"]
            r=u["proof"]
            assert (r["cfg"],r["arm"],r["j"])==(pin(cfg),a,j)
            assert r["saved"]==sha(d/f"{a}_{j}_state.pt")
            assert len(group)==len(ROLES)==len(r["log"])
            q[a,j]=u,v
            last=None
            prefix=[]
            if j%2:assert r["log"][:3]==q[a,j-1][0]["proof"]["log"][:3]
            for k,(message,z) in enumerate(zip(group,r["log"],strict=True)):
                t=z["reply"]
                assert z["before"]==last and z["query"]==pin(message)
                assert len(z["raw"])==len(z["ids"])==t["pieces"]<=128
                assert t["ended"]==(3 in z["ids"]) and t["attempts"]==sum(b!=c for b,c in zip(z["ids"],z["raw"]))
                last=t["state"]
                answer=t["text"]
                mark="none"
                if ROLES[k]!="quiet"and answer.strip():
                    item=dict(before=prefix.copy(),request=message,response=answer)
                    mark=pin(item)
                    assert content.setdefault(mark,item)==item
                labs[a,j,k]=mark
                prefix.append((message,answer))
    ids=sorted(content,key=lambda x:pin(["teatime",i,x]))
    pack="".join(json.dumps(dict(id=n,**content[x]),ensure_ascii=True)+"\n" for n,x in enumerate(ids,1)).encode("ascii")
    loc=d/"cards.jsonl"
    assert loc.resolve()==loc
    if not loc.exists():
        with loc.open("xb")as f:f.write(pack)
    assert loc.read_bytes()==pack
    return cfg,q,labs,{k:n for n,k in enumerate(ids,1)},sha(loc)


if __name__=="__main__":
    i=int(sys.argv[2])
    _,_,_,order,digest=gather(Path(sys.argv[1]),i)
    print("TEATIME",i,len(order),digest)
