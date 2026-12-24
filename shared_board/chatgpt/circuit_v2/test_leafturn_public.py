"""LEAFTURN. Reopen the six blind rating records against the original hashes."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
import leafturn_blind as b

ORDER="b104b375c1552690d5b98a79da3fda7aa41b77ac66409661b187d87cfa3bab80"
RECORDS=["260832e81825794377d3bf07d35329ecd2a50d81e3ffe8282a417f3d1e5d8844","26b797a57da3232ec01e1389c8123233395bbaae8de0bb7de8bbae10135f1eba","06277534c249ab26688dbaa62c612a95cf846c02a2f6f9c74ae23b912e62d4a8","2aa33f2951098d915d54956999b06c053c8cd9adaf40d3998f3f3e4bfbafd5b2","b8f0d7d90c779bf14fbd8d287efa0a91efdedd8a39bd520b18b74a50d337b5a7","32a10cf9a23448445823cd750a8d97ee674c365101aead84f192d13af4b0d5dd"]
WORDS="readable fidelity continuity cause ending distinctive".split()
GRADES=WORDS+" conflict loop cut".split()
TITLES=tuple(x[0]for x in b.VERSIONS)


def totals(t):
    title={}
    rows=t["ratings"]
    assert len(rows)==54
    seals=[]
    mapping=[]
    for j in range(6):
        chosen=sorted((v for v in rows if v["case"]==j),key=lambda v:v["position"])
        assert [v["position"]for v in chosen]==list(range(9))
        marks=[]
        place=[]
        for v in chosen:
            assert (v["world"],v["side"])==b.GROUPS[j]
            k=v["seed"],v["name"],j
            assert k not in title and v["seed"]in (1,2,3)
            assert all(0<=v[l]<=2 for l in WORDS)and all(v[l]in (0,1)for l in ("conflict","loop","cut"))
            assert sum(v[l]for l in WORDS)==v["total"]
            marks.append("".join(str(v[l])for l in GRADES[:-1]))
            place.append((v["seed"]-1)*3+TITLES.index(v["name"]))
            title[k]=v
        mapping.append(place)
        seal=b.sig(dict(order=ORDER,case=j,scores=marks))
        assert seal==RECORDS[j]
        seals.append(seal)
        by_story=defaultdict(set)
        for x,y in zip(chosen,marks):by_story[x["text"]].add(y)
        assert all(len(z)==1 for z in by_story.values())
    b.validate(mapping)
    raw=[[dict(seed=i,name=m)for i in (1,2,3)for m in TITLES]for k in range(6)]
    panels=[]
    for j,order in enumerate(raw):
        row=[]
        for u in order:
            q=title[u["seed"],u["name"],j]
            row.append(dict(seed=q["seed"],version=TITLES.index(q["name"]),token=q["token"],cut=q["cut"],panel=q["panel"]))
        panels.append(row)
    receipt=dict(order=mapping,versions=b.sig(b.VERSIONS),cases=b.sig(b.GROUPS),panel=b.sig(panels),
                 prompts=b.sig(list(map(b.task,range(6)))),script=b.digest(Path(__file__).with_name("leafturn_blind.py")))
    assert b.sig(receipt)==ORDER
    for i in (1,2,3):
        cumulative={}
        for m in TITLES:
            z=[title[i,m,k]for k in range(6)]
            a={l:sum(q[l]for q in z)for l in GRADES+["total"]}
            a["pairs"]=sum(z[j]["fidelity"]==z[j+1]["fidelity"]==2 for j in range(0,6,2))
            a["perfect"]=sum(v["fidelity"]==2 for v in z)
            cumulative[m]=a
            t["panels"].append(dict(seed=i,name=m,**a))
        for a,d in (("raw","linked"),("mass","linked"),("mass","raw")):
            gap={k:cumulative[a][k]-cumulative[d][k]for k in GRADES+["total"]}
            wins=sum(title[i,a,j]["total"]>title[i,d,j]["total"]for j in range(6))
            ties=sum(title[i,a,j]["total"]==title[i,d,j]["total"]for j in range(6))
            ok=int(wins>=4 and gap["total"]>=12 and gap["cause"]>=3 and
                   min(gap[l]for l in WORDS)>=0 and gap["conflict"]<=0)
            t["decision"].append(dict(seed=i,name=a,reference=d,**gap,wins=wins,ties=ties,losses=6-wins-ties,screen=ok))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    t["ratings"]=list(table("leafturn","ratings"))
    totals(t)
    for k in ("panels","decision"):assert list(table("leafturn",k))==t[k]
    ref={}
    for name,kind,a in (("raw","originalitems","twice"),("mass","items","twice"),("linked","items","linked")):
        for r in table("braidr",kind):
            if r["arm"]==a and r["form"]=="return":ref[r["seed"],name,r["j"],r["d"]]=r
    for x in t["ratings"]:
        r=ref[x["seed"],x["name"],x["world"],x["side"]]
        assert x["token"]==r["fingerprint"]and x["cut"]==1-r["ended"]
    assert len(ref)==3*3*48
    for m in TITLES:
        for i in (1,2,3):
            deck={(j,d):x for (seed,label,j,d),x in ref.items()if seed==i and m==label}
            assert len(deck)==48
            pairs=[(x,deck[j,d^1])for (j,d),x in deck.items()if not d%2]
            assert len(pairs)==24
            n=[sum(a[k]*b[k]for a,b in pairs)for k in ("tool","role","event")]
            print("paired",m,i,*n,sum(x["copied"]for x in deck.values()),sum(x["lines"]for x in deck.values()))
    print("LEAFTURN",len(t["ratings"]),len(ref),sum(x["screen"]for x in t["decision"]))


if __name__=="__main__":check()
