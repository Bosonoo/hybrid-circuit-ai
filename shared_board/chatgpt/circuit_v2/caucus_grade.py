"""CAUCUS. Export audits from matched saved outputs. No private states or responses."""
from collections import Counter
import csv, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import kinship_cases as z
from kinship_cases import c
import report

ARMS=("native","sham","strengthen","presence","next","first","inhibit","previous",
      "error","always","exchange","intention")


def verify_pairing(rows):
    assert len(rows)%16==0
    for j,(x,y) in enumerate(rows):
        other,alt=rows[j^12]
        reverse,q=rows[j^2]
        assert len(x)==6 and x[5]==30+j%2
        assert x[0:4:2]==other[2::-2] and x[1::2]==other[1::2] and x[-2]==other[-2]
        assert reverse[:4]==x[:4] and reverse[4]!=x[4] and reverse[5]==x[5]
        assert alt[0]==q[0]!=y[0] and set(x[:4:2])=={alt[0],y[0]}


def scores(rows,result):
    verify_pairing(rows)
    codes=result["outputs"]
    assert set(codes)==set(ARMS) and codes["native"]==codes["sham"]
    assert all(len(v)==len(rows) for v in codes.values())
    n=len(rows)
    # Bits 0–5 describe a single final response. No payload encodes an actual word.
    packed={a:[]for a in ARMS}
    for a in ARMS:
        for j,((x,y),u)in enumerate(zip(rows,codes[a],strict=True)):
            seq=c.unpack(u)
            value=int(seq==y)
            value+=2*(seq[0]==y[0])
            value+=4*(seq[0]==rows[j^12][1][0])
            value+=8*(seq[0]<9 and seq[0]not in x[:4:2])
            value+=16*(seq[-1]==c.END)
            value+=32*(len(y)==4 and seq[1:3]==y[1:3])
            assert not value&1 or value&2
            if not result["review"][j] and a!="always":assert u==codes["native"][j]
            packed[a].append(value)
    def encode(items):
        return "b"+bytes(items).hex()
    flags=[]
    for j in range(n):
        r=result["rank"][j]
        assert 1<=r<=33
        flags.append(r+64*int(result["beats"][j])+128*int(result["review"][j]))
    out=[]
    for j in range(0,n,16):
        out.append(dict(group=j//16,keys=encode(flags[j:j+16]),
                   ties=sum(int(v)<<t for t,v in enumerate(result["tied"][j:j+16])),
                   **{a:encode(packed[a][j:j+16])for a in ARMS}))
    return out


def grade(block):
    n=len(block)*8
    assert [v["group"]for v in block]==list(range(len(block))) and n in (1944,3888)
    def expand(col):
        assert all(v[col].startswith("b")and len(v[col])==33 for v in block)
        return b"".join(bytes.fromhex(v[col][1:])for v in block)
    native=expand("native")
    keys=expand("keys")
    ref=[]
    for j in (0,1):
        ids=range(j,2*n,2)
        misses=[t for t in ids if not native[t]&2]
        ref.append(dict(question="person" if j==0 else "event",n=n,incorrect=len(misses),
                top2=sum((keys[t]&63)<=2 for t in misses),top5=sum((keys[t]&63)<=5 for t in misses),
                ahead=sum(bool(keys[t]&64)for t in misses),
                eligible=sum(bool(keys[t]&128)for t in ids),
                ties=sum(bool(block[t//16]["ties"]&(1<<(t%16)))for t in ids)))
    out={}
    for a in ARMS:
        v=expand(a)
        assert max(v)<64 and all((u&14) in (0,2,4,8)for u in v)
        assert all(not u&1 or u&18==18 for u in v)
        if a!="always": assert all(w==b or f&128 for w,b,f in zip(v,native,keys))
        if a=="sham":assert native==v
        hit=[u&1 for u in v]
        good=[hit[t]*hit[t+1]for t in range(0,2*n,2)]
        r=dict(mode=a,n=n,person=sum(hit[::2]),event=sum(hit[1::2]),both=sum(good),
               groups=sum(all(good[t:t+8])for t in range(0,n,8)))
        for j,name in enumerate(("p","e")):
            ids=range(j,2*n,2)
            def cnt(func):
                return sum(int(bool(func(v[t],native[t],keys[t])))for t in ids)
            for field,fn in (
                ("actor",lambda u,b,f:u&2),("other",lambda u,b,f:u&4),
                ("missing",lambda u,b,f:u&8),("ends",lambda u,b,f:u&16),
                ("tools",lambda u,b,f:u&32),("donor",lambda u,b,f:u&4 and f&128),
                ("eligible",lambda u,b,f:f&128),
                ("changed",lambda u,b,f:(u&14)!=(b&14)),
                ("repair",lambda u,b,f:u&1 and not b&1),
                ("spoil",lambda u,b,f:b&1 and not u&1)):
                r[name+"_"+field]=cnt(fn)
        out[a]=r
    return out,ref


def decisions(index):
    for i in (1,2,3):
        for a in ("rc","gru"):
            box={key[2:]:part for key,part in index.items()if key[:2]==(i,a)}
            if len(box)!=6:continue
            base=advantage=old=extra=complete=transfer=1
            for (course,split),part in box.items():
                n=part["native"]["n"]
                u=part["previous"]
                if split=="trained"or course=="mixed":
                    old&=all((u[q]-part["native"][q])*100>=-n for q in ("person","event"))
                    extra&=all((part["error"][q]-u[q])*100>=-n for q in ("person","event"))
                else:
                    base&=(u["event"]-part["native"]["event"])*100>=20*n
                    advantage&=all((u["event"]-part[t]["event"])*100>=10*n for t in ("presence","next","strengthen"))
                    complete&=(u["both"]-part["native"]["both"])*100>=15*n
                    extra&=(part["error"]["event"]-u["event"])*100>=5*n
                if split=="independent":
                    v=part["exchange"]
                    transfer&=v["e_eligible"]>0 and v["e_donor"]*10>=7*v["e_eligible"]
                extra&=all(part["error"][s+"_spoil"]<=u[s+"_spoil"]for s in ("p","e"))
            yield dict(seed=i,arm=a,hard=base,rivals=advantage,kept=old,donor=transfer,subtract=extra,
                       complete_gain=complete,signal=base*advantage*old*transfer,
                       joint=base*advantage*old*transfer*complete)


def reduce(rows):
    index={}
    for tag,r in rows:
        index.setdefault(tuple(tag.values()),[]).append(r)
    summary=[]; ranks=[]; metrics={}
    for key,block in index.items():
        tag=dict(zip(("seed","arm","course","split"),key))
        metrics[key],q=grade(block)
        summary.extend({**tag,**s}for s in metrics[key].values())
        ranks.extend({**tag,**s}for s in q)
    return dict(summary=summary,ranks=ranks,decisions=list(decisions(metrics)))


def emit():
    import caucus as s
    h=report.DATA
    rows=[]; index=[]
    for i in (1,2,3):
        for a in ("rc","gru"):
            for name in z.VERSIONS:
                tag=dict(seed=i,arm=a,course=name)
                p=h/"v2caucus"/f"{i}_{a}_{name}_exam.json"
                q=p.with_name(p.name.replace("_exam","_repeat"))
                seen=[s.read(t)for t in (p,q)]
                d=seen[0]["proof"]
                assert d==seen[1]["proof"] and d["code"]==s.code()
                folder=s.k.site(h,i,a,name)
                prior=s.read(folder/"exam.json")["proof"]
                assert d["reference"]==c.seal(prior)
                assert d["pin"]==s.read(folder/"step32000.json")["net"]
                lessons=z.make(i)
                sets=dict(trained=z.flatten(sorted(set(z.chain.from_iterable(lessons[name])))),
                          independent=z.panels(i,name,lessons)[2])
                assert c.seal(sets)==d["stimuli"]
                for split,deck in sets.items():
                    view=d["views"][split]
                    assert prior["cases"][split]==view["outputs"]["native"]
                    packed=scores(deck,view)
                    rows.extend((dict(**tag,split=split),r)for r in packed)
                index.append(dict(**tag,weights=d["parameters"],width=d["width"],
                            snapshot=d["pin"],stimuli=d["stimuli"],code=c.seal(d["code"]),
                            checked=c.seal(d),exam=s.sha(p),repeat=s.sha(q),
                            seconds=round(sum(v["seconds"]for v in seen),4)))
    values=reduce(rows)
    values["fits"]=index
    full=[{**a,**b}for a,b in rows]
    for j in range(0,len(full),500):
        report.output(f"caucus_pairs_{j//500+1:03d}.csv",full[j:j+500])
    for k,x in values.items():report.output(f"caucus_{k}_001.csv",x)
    print("CAUCUS",len(full),"groups",len(index),"fits")


def table(k):
    paths=sorted((Path(__file__).resolve().parent/"metrics").glob(f"caucus_{k}_???.csv"))
    rows=[]
    for j,p in enumerate(paths,1):
        assert p.name==f"caucus_{k}_{j:03d}.csv"
        with p.open(encoding="utf-8-sig",newline="")as fp:
            part=list(csv.DictReader(fp))
        assert 0<len(part)<=500 and (j==len(paths)or len(part)==500)
        rows.extend(part)
    return rows


def public():
    rows=[]
    for rec in table("pairs"):
        tag={k:rec.pop(k)for k in ("seed","arm","course","split")}
        tag["seed"]=int(tag["seed"])
        for k in ("group","ties"):rec[k]=int(rec[k])
        rows.append((tag,rec))
    assert len(rows)==(243*6+486-243)*6
    result=reduce(rows)
    assert len(table("fits"))==18 and len(result["decisions"])==6
    for k,part in result.items():
        assert [{f:str(v)for f,v in r.items()}for r in part]==table(k)
    for r in result["decisions"]:print(*(r[k]for k in r))
    print("CAUCUS independent paired reconstruction passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==2
    if sys.argv[1]=="emit":emit()
    elif sys.argv[1]=="test":public()
    else:raise ValueError(sys.argv[1])
