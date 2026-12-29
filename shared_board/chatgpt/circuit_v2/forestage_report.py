"""FORESTAGE. Verify Compact against the historical 12-layer author. Mask previously unseen drafts."""
from pathlib import Path
import sys,json,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import forestage_read as run
import forestage_counts as check
from playroom_report import examine,Lexicon,pin,read,sha,DECK,LIMIT,command,annotate,challenge,output,phys


from playroom_report import words,sentences,overlap,packet,silent,short
from forestage_trials import tests,DONT,PANELS,MORE
from functools import lru_cache


@lru_cache(4096)
def traces(tool,text):
    # Same 192-problem reference for both authors, plus narrower training-specific matches.
    whole={tuple(x.lower()for x in v)for v in sentences(text)}
    prose=words(text)
    p0=e0=joint=act=0
    for obj,key in MORE.items():
        for r in key:
            v,w=words(r.problem)in whole,words(r.effect)in whole
            p0|=int(v)
            e0|=int(w)
            joint|=int(v and w)
            if obj==tool:
                term=words(r.act.replace("~",tool))
                act|=int(v and w and any(prose[j:j+len(term)]==term for j in range(len(prose)-len(term)+1)))
    return dict(extra_problem=p0,extra_effect=e0,extra_pair=joint,extra_all=act)


def expanded(i,a,z,lex,pool):
    assert z["fresh"]==run.fit.FRESH
    for p in PANELS:
        data=tests(p)
        for j,q in enumerate(data):
            b,lane=divmod(j,12)
            parent=z["expanded"][str(b)]
            t=parent["answers"][p]
            section=data[12*b:12*b+12]
            assert t["cue"]==pin([v["ask"]for v in section])
            assert parent["account"]==pin([v["start"]for v in section])
            pre=packet(parent["entry"],lane,lex)
            reply=packet(t["response"],lane,lex)
            later=packet(t["later"],lane,lex)
            text,ids,done,attempt,route,bad=reply
            tool,person,place=q["role"]
            terms=words(text)
            names=int(all(s.lower()in terms for s in q["role"]))
            tape=t["response"]["lexical"][lane]
            def match(s,k):
                target=[*lex.ids(s),3]
                assert len(target)<=5
                return tape[5*k:5*k+len(target)]==target
            internal=int(all(match(s,k)for k,s in enumerate(q["role"])))
            item=dict(tool=tool,person=person,place=place,purpose=q["aim"],story=text)
            active=p not in DONT
            key=pin(item)if active and ids else "none"
            if key!="none":assert pool.setdefault(key,item)==item
            ready=silent(pre)
            denied=pre[5]+bad+later[5]
            follow=int(short(later,q["foil"][2]))
            quiet=silent(reply)
            passed=int(ready and done and not denied and follow and (bool(ids)if active else quiet))
            yield dict(seed=i,arm=a,family="new",panel=p,j=j,goal=-1,seen=0,prompt=pin(q),
                origin=parent["anchor"],after=t["end"],attempt=pin(attempt),response=pin(ids),
                route=pin(route),later_reply=pin(later[1]),internal=internal,mentions=names,story=int(active),
                pieces=len(ids),words=len(terms),ended=int(done),quiet=quiet,ready=ready,
                excess=int(not ready or not active and not quiet),raw=denied,follow=follow,
                eligible=passed,signature=key,**overlap(q,item,True))


def report(h):
    def path_for(i,a):return run.place(h,i,a)
    table=dict(runs=[],items=[],prior=[],orders=[],tools=[],stories=[],packs=[])
    for i in (1,2,3):
        if not all((path_for(i,a)/"repeat.json").exists()for a in run.ALL):continue
        lex=Lexicon(h,i)
        pool={};attempts=[]
        for a in run.ALL:
            path=path_for(i,a)
            x,y=[read(path/(v+".json"))for v in ("exam","repeat")]
            z=x["proof"]
            assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
            assert (z["seed"],z["arm"],z["deck"],z["limit"])==(i,a,DECK,LIMIT)
            assert z["code"]==run.code()
            ref=run.confirm(h,i,a)
            assert pin(ref)==z["model"]["control"]
            data=dict(tools=list(phys(i,a,z,lex)),items=list(command(i,a,z,lex,ref)),
                      prior=list(annotate(z["earlier"],i,a,lex,LIMIT)),orders=list(challenge(i,a,z,lex)))
            if a=="compact":
                run.prior_match(h,i,z)
                for k,t in data.items():
                    parent=[dict(r,arm=a)for r in run.rows(k,"longkeel")if r["seed"]==i and r["arm"]=="twelve"]
                    assert parent==t,k
            for k,t in data.items():table[k].extend(t)
            table["runs"].append(dict(seed=i,arm=a,steps=z["steps"],exam=x["stamp"],repeat=sha(path/"repeat.json"),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
                temp=max(x["temp"],y["temp"]),peak=max(x["peak"],y["peak"]),
                old_steps=z["original_steps"],fresh=z["fresh"],deck=z["challenge"],**z["model"],scripts=pin(z["code"]),**{k:pin(t)for k,t in data.items()}))
            attempts.extend(examine(i,a,z,lex,pool))
            attempts.extend(expanded(i,a,z,lex,pool))
        for r in attempts:
            key=r["signature"]
            if key!="none":
                item=pool[key]
                r.update(traces(item["tool"],item["story"]))
            else:r.update(traces("",""))
        prior={x["signature"]:x["card"]for x in run.rows("stories","longkeel")if x["seed"]==i and x["card"]}
        old=sorted(set(pool)&set(prior))
        new=sorted(set(pool)-set(prior))
        random.Random(43216627+71*i).shuffle(new)
        order=new+old
        index={key:n for n,key in enumerate(order,1)}
        cards=[dict(card=index[s],**pool[s])for s in new]
        for r in attempts:r["card"]=index.get(r["signature"],0)
        dest=run.place(h,i,"compact").parent/f"cards{i}.jsonl"
        assert dest==dest.resolve()
        raw="".join(json.dumps(v,ensure_ascii=True,separators=(",",":"))+"\n"for v in cards)
        if not dest.exists():
            with dest.open("x",encoding="ascii",newline="")as writer:writer.write(raw)
        assert raw.encode()==dest.read_bytes()
        pack=dict(seed=i,n=len(cards),cards=pin(cards),full=len(order),old=len(old),source=pin(attempts))
        table["packs"].append(pack)
        table["stories"].extend(attempts)
        print("FORESTAGE",i,len(cards),pack["cards"],flush=True)
    table.update(check.total(**table))
    for k,b in table.items():
        for j in range(0,len(b),432):output(f"forestage_{k}_{j//432+1:03d}.csv",b[j:j+432])
    check.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
