"""TANDEM. Export masked evidence only from exact full examinations."""
from pathlib import Path
import sys,random,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tandem_read as run
from tandem_train import place,read,sha,pin,school,STEPS,COURSES,FAMILIES,ROOT,sites
from loom_counts import rows,buckets
from report import output
from playroom_report import words,overlap
from forestage_report import traces
from foundry_grade import silent,short
from tandem_loss import course as course_proof


def decode(entry,query,lex):
    assert entry["query"]==pin(query)
    raw=entry["proposed"]
    ids=entry["output"]
    ended=ids[-1]==3
    assert 1<=len(raw)==len(ids)<=128 and (ended or len(ids)==128)
    assert 3 not in ids[:-1] and all(0<=a<4096 for a in raw+ids)
    assert all(lex.legal[v]and (a==v)==bool(lex.legal[a])for a,v in zip(raw,ids,strict=True))
    visible=ids[:-1]if ended else ids
    return lex.decode(visible),visible,ended,raw,None,sum(int(x!=y)for x,y in zip(raw,ids))


def examine(tags,proof,lex,pool):
    for f in run.SETS:
        for p in run.PANELS:
            for j,q in enumerate(run.observations(f,p)):
                b,lane=divmod(j,12)
                parent=proof["data"][f+str(b)]
                branch=parent["branches"][p]
                intro=decode(parent["base"][lane],q["start"],lex)
                reply=decode(branch["ask"][lane],q["ask"],lex)
                after=decode(branch["later"][lane],q["later"],lex)
                text,ids,done,attempt,_,bad=reply
                key,person,place=q["role"]
                card=dict(tool=key,person=person,place=place,purpose=q["aim"],story=text)
                active=p!="cancel"
                sig=pin(card)if ids and active else "none"
                if sig!="none":assert pool.setdefault(sig,card)==card
                mask=bad+intro[5]+after[5]
                follow=int(short(after,q["foil"][2]))
                waiting=silent(reply)
                ready=silent(intro)
                ok=int(ready and not mask and follow and done and (bool(ids)if active else waiting))
                yield dict(**tags,family=f,panel=p,j=j,story=int(active),entry=parent["state"],after=branch["after"],
                     end=branch["end"],request=pin(q),receipt=pin((intro,reply,after)),attempt=pin(attempt),
                     response=pin(ids),later=pin(after[1]),words=len(words(text)),pieces=len(ids),
                     follow=follow,ended=int(done),quiet=waiting,ready=ready,
                     missed_stops=sum(int(not a[2])for a in (intro,reply,after)),raw=mask,eligible=ok,
                     mentions=int(all(s.lower()in words(text)for s in q["role"])),signature=sig,
                     **overlap(q,card,f=="new"),**traces(key,text))


def report(h):
    table=dict(runs=[],items=[],guided=[],packs=[])
    for i in (1,2,3):
        combinations=[(c,f)for c in COURSES for f in FAMILIES]
        if not all((place(h,i,c,f)/"repeat.json").exists()for c,f in combinations):continue
        lex=sites.Lexicon(h,i)
        pool={};attempts=[]
        for c,f in combinations:
            d=place(h,i,c,f)
            fit,_=course_proof(h,i,c,f)
            assert fit["replay"]==10 and fit["weights"]==sha(d/"writer.pt")
            trial=read(d/"fit.json")
            x,y=[read(d/(v+".json"))for v in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and x["stamp"]==y["stamp"]==pin(p)
            assert p["cfg"]==run.config(trial["cfg"])and p["model"]==fit["state"]
            tags=dict(seed=i,arm=c+"_"+f)
            g=[dict(**tags,**v)for v in p["guided"]]
            table["guided"].extend(g)
            attempts.extend(examine(tags,p,lex,pool))
            table["runs"].append(dict(**tags,model=p["model"],exam=x["stamp"],clock=p["ticks"],
                work=p["offdiag"],peak_kv=p["longest"],file=sha(d/"exam.json"),repeat=sha(d/"repeat.json"),
                forward_ms=round(x["seconds"]*1000),reverse_ms=round(y["seconds"]*1000),
                peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),guided=pin(g)))
        keys=sorted(pool)
        random.Random(905563+8179*i).shuffle(keys)
        marks={v:j for j,v in enumerate(keys,1)}
        cards=[dict(card=j,**pool[v])for v,j in marks.items()]
        raw="".join(json.dumps(x,separators=(",",":"),ensure_ascii=True)+"\n"for x in cards).encode("ascii")
        dest=h/ROOT/str(i)/"cards.jsonl"
        assert dest.resolve()==dest
        if not dest.exists():
            with dest.open("xb") as f:f.write(raw)
        assert raw==dest.read_bytes()
        for r in attempts:r.update(card=marks.get(r["signature"],0))
        table["items"].extend(attempts)
        table["packs"].append(dict(seed=i,n=len(keys),cards=pin(cards),source=pin(attempts)))
        print("TANDEM",i,len(keys),pin(cards))
    assert table["packs"]
    import tandem_counts as count
    table.update(count.recover(table))
    for k,g in table.items():
        for j in range(0,len(g),480):output(f"tandem_{k}_{1+j//480:03d}.csv",g[j:j+480])
        assert list(rows(k,"tandem"))==g
    count.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
