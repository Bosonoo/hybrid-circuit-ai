"""TEACUP. Mask only distinct active responses that do not already have a reading."""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teatime_mask as prior
from teatime_mask import cases,ROLES,pin,sha,deck

ARMS=("direct","mouth","supply","bare")

def verified(path):
    assert path.resolve()==path
    z=json.loads(path.read_bytes())
    assert 0<z["seconds"]<7200 and pin(z["proof"])==z["digest"]
    return z


def gather(h,i):
    cfg,earlier,tags,known,digest=prior.gather(h,i)
    d=h/"v2teacup30"/str(i)
    assert d.resolve()==d and all(not (p/".git").exists()for p in (d,*d.parents))
    l,r=[verified(d/(s+".json"))for s in ("exam","repeat")]
    assert l["proof"]==r["proof"]
    proof=l["proof"]
    profile=proof["config"]
    assert profile["code"]==sha(Path(__file__).with_name("teacup_run.py"))
    assert profile["base"]==pin(cfg)and profile["deck"]==cases.audit()
    assert len(proof["marks"])==8 and len(proof["items"])==16
    assert profile["history"]==pin([earlier["direct",j][0]["digest"]for j in range(16)])
    books,labs,texts={}, {}, {}
    for j,group in enumerate(deck()):
        a,b=[verified(d/f"{s}_{j}.json")for s in ("exam","repeat")]
        assert a["proof"]==b["proof"] and a["digest"]==proof["items"][j]
        books[j]=a,b
        data=a["proof"]["replies"]
        assert [u["direct"]for u in data]==earlier["direct",j][0]["proof"]["log"]
        if j%2:assert data[:3]==books[j-1][0]["proof"]["replies"][:3]
        prefix=[]
        for k,(text,u)in enumerate(zip(group,data,strict=True)):
            assert set(u)==set(ARMS)
            assert u["direct"]["base"][0]==u["mouth"]["raw"][0]
            assert u["supply"]["base"][0]==u["bare"]["raw"][0]
            for name in ARMS:
                z=u[name]
                assert z["before"]==u["direct"]["before"] and z["query"]==pin(text)
                assert z["bank"]==u["direct"]["bank"] and z["prob"]==u["direct"]["prob"]
                answer=z["reply"]["text"]
                if name in ("bare","mouth"):assert z["raw"]==z["base"]
                key="none"
                if ROLES[k]!="quiet"and answer.strip():
                    card=dict(before=prefix.copy(),request=text,response=answer)
                    key=pin(card)
                    if key not in known:assert texts.setdefault(key,card)==card
                if name=="direct":assert tags[name,j,k]==key
                labs[name,j,k]=key
            prefix.append((text,u["direct"]["reply"]["text"]))
    order=sorted(texts,key=lambda key:pin((i,key,"teacup")))
    ranks={key:n for n,key in enumerate(order,1)}
    pack="".join(json.dumps(dict(id=n,**texts[key]),ensure_ascii=True)+"\n"for key,n in ranks.items()).encode("ascii")
    dest=d/"cards.jsonl"
    assert dest.resolve()==dest
    if not dest.exists():
        with dest.open("xb")as f:f.write(pack)
    assert dest.read_bytes()==pack
    return proof,books,labs,known,digest,ranks,sha(dest)


if __name__=="__main__":
    i=int(sys.argv[2])
    *_,ranks,digest=gather(Path(sys.argv[1]),i)
    print("TEACUP",i,len(ranks),digest)
