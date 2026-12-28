"""SEEDBED. Verify exact replay, separate proposal statistics from independent reading."""
from pathlib import Path
from collections import Counter
import hashlib,json,random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seedbed_cases as task
from seedbed_cases import ARMS,ACTIVE,SEEDS,LIMIT,PANELS,pin,seal,cases
from plotpoint_view import packet,Lexicon
from plainread_sources import matches,words,output,LESSONS
from loom_counts import rows,buckets
import seedbed_counts as audit


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def source(h,i):
    d=h/"v2seedbed28"/str(i)
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    x,y=[json.loads((d/(v+".json")).read_bytes())for v in ("exam","repeat")]
    z=x["proof"];k=z["cfg"]
    check,=[u for u in rows("hands","midscene")if u["seed"]==i and u["arm"]=="compose"]
    assert pin(z)==x["stamp"]==y["stamp"]and z==y["proof"]
    assert k["model"]==check["model"]and k["parent"]==check["exam"]and k["seed"]==i
    assert k["deck"]==seal()and k["count"]==52733417
    assert k["code"]["study"]==[sha(Path(__file__).with_name(f+".py"))for f in ("seedbed_cases","seedbed_cell","seedbed_run")]
    meta=dict(seed=i,count=k["count"],model=k["model"],exam=x["stamp"],repeat=sha(d/"repeat.json"),
              exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
              deck=k["deck"],parent=k["parent"],scripts=pin(k["code"]),ticks=z["ticks"])
    charges=[dict(seed=i,phase=p,**r)for p,w in zip(("exam","repeat"),(x,y))for r in w["costs"]]
    assert len(charges)==2*len(PANELS)*15
    return meta,charges,z["trace"]


def rates(i,results,lex):
    for p in PANELS:
        tag=cases(p)
        group=results["results"][p]
        assert pin([q["cue"]for q in tag])==group["cue"]
        for j,q in enumerate(tag):
            opening=packet(results["opening"],j,lex)
            ready=int(opening[2]and not opening[1]and not opening[5]and opening[3][0]==3)
            base=packet(group["base"],j,lex)
            a,b,c=q["role"]
            for arm in ARMS:
                for d,z in enumerate(group["drafts"][arm]):
                    stream=z["ids"][j]
                    raw=z["attempts"][j]
                    n=len(stream)
                    assert 0<n<=LIMIT and len(raw)==n and all(0<=v<4096 for v in raw)
                    done=stream[-1]==3
                    ids=stream[:-1]if done else stream
                    assert (done or n==LIMIT)and all(v>=8 and lex.legal[v]for v in ids)
                    invalid=sum(not lex.legal[v]for v in raw)
                    text=lex.decode(ids)
                    assert done or n==LIMIT
                    if arm=="held":
                        assert (text,ids,done,raw,invalid)==(*base[:4],base[5])
                    content=words(text)
                    target=words(q["other"][2 if q["need"]==0 else 1])
                    exact=int(p=="other"and content==target and done and not invalid)
                    card=None
                    reuse=joint=0
                    if p in ACTIVE and ids:
                        card=dict(person=b,place=c,tool=a,purpose=q["aim"],story=text)
                        u,v,w=map(set,matches(card))
                        reuse=int(any(LESSONS[t][0]==a for t in u&w))
                        joint=int(any(LESSONS[t][0]==a for t in u&v&w))
                    quiet=int(done and not ids and raw[0]==3)
                    facts=int(all(w.lower()in content for w in q["role"]))
                    yield card,dict(seed=i,panel=p,j=j,arm=arm,draw=d,heard=pin((q["base"],q["cue"])),
                          state=group["snapshot"],prompt=pin(q["cue"]),reply=pin(ids),attempt=pin(raw),
                          ready=ready,pieces=len(ids),ended=int(done),quiet=quiet,exact=exact,
                          facts=facts,spoiled=int(not ready or p=="cancel"and not quiet),
                          invalid=invalid,reuse=reuse,all_parts=joint,hits=z["hits"][j],
                          changed=z["changed"][j],base_nll=round(z["loss"][j]*1000000))


def collect(h,i):
    meta,charges,t=source(h,i)
    table=list(rates(i,t,Lexicon(h,i)))
    assert len(table)==len(PANELS)*12*16
    unique={pin(v):v for v,r in table if v}
    deck=sorted(unique)
    random.Random(3391027+15589*i).shuffle(deck)
    index={key:q+1 for q,key in enumerate(deck)}
    cards=[dict(num=index[key],**unique[key])for key in deck]
    data=[dict(**r,num=index[pin(v)]if v else 0)for v,r in table]
    return dict(**meta,cards=pin(cards),counted=len(cards),items=pin(data),charges=pin(charges)),data,charges,cards


def report(h):
    table=dict(runs=[],items=[],charges=[])
    for i in SEEDS:
        d=h/"v2seedbed28"/str(i)
        if not (d/"repeat.json").exists():continue
        run,data,cost,cards=collect(h,i)
        table["runs"].append(run)
        table["items"].extend(data)
        table["charges"].extend(cost)
        dest=d/"cards.jsonl"
        assert dest.resolve()==dest
        raw="".join(json.dumps(row,ensure_ascii=True,separators=(",",":"))+"\n"for row in cards)
        if dest.exists():assert raw==dest.read_text(encoding="ascii")
        else:
            with dest.open("x",encoding="ascii",newline="")as f:f.write(raw)
        print("SEEDBED",i,run["counted"],run["cards"])
    table.update(audit.total(**table))
    for k,group in table.items():
        for b in range(0,len(group),480):output(f"seedbed_{k}_{b//480+1:03d}.csv",group[b:b+480])
    audit.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
