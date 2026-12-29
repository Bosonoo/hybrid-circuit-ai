"""BACKLOT. Fold repeated cards into their masked ratings and withhold every new one."""
from pathlib import Path
import sys,json,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import backlot_read as run
import backlot_counts as check
from playroom_report import examine,Lexicon,pin,read,sha,DECK,LIMIT,command,annotate,challenge,output,phys


from playroom_report import words,sentences,overlap,packet,silent,short
from forestage_trials import tests,DONT,PANELS,MORE
from functools import lru_cache


from forestage_report import traces,expanded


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
                    parent=[dict(r,arm=a)for r in run.rows(k,"repertoryfinal")if r["seed"]==i and r["arm"]=="full"]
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
        prior,conflict=check.oldmarks(i)
        old=sorted(set(pool)&set(prior))
        new=sorted(set(pool)-set(prior))
        random.Random(85420297+71*i).shuffle(new)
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
        pack=dict(seed=i,n=len(cards),cards=pin(cards),full=len(order),old=len(old),conflicts=len(set(old)&conflict),source=pin(attempts))
        table["packs"].append(pack)
        table["stories"].extend(attempts)
        print("BACKLOT",i,len(cards),pack["cards"],flush=True)
    table.update(check.total(**table))
    for k,b in table.items():
        for j in range(0,len(b),432):output(f"backlot_{k}_{j//432+1:03d}.csv",b[j:j+432])
    check.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
