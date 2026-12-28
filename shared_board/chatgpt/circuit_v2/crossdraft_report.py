"""CROSSDRAFT. Replay the identically trained one-layer control. Mask previously unseen drafts."""
from pathlib import Path
import sys,json,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossdraft_read as run
import crossdraft_counts as check
from playroom_report import examine,Lexicon,pin,read,sha,DECK,LIMIT,command,annotate,challenge,output,phys


def report(h):
    def path_for(i,a):return (run.previous if a==run.CONTROL else run).place(h,i,a)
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
            assert z["code"]==(run.previous if a==run.CONTROL else run).code()
            ref=run.confirm(h,i,a)
            assert pin(ref)==z["model"]["control"]
            data=dict(tools=list(phys(i,a,z,lex)),items=list(command(i,a,z,lex,ref)),
                      prior=list(annotate(z["earlier"],i,a,lex,LIMIT)),orders=list(challenge(i,a,z,lex)))
            if a==run.CONTROL:
                for k,t in data.items():
                    parent=[r for r in run.rows(k,"playroom")if r["seed"]==i and r["arm"]==a]
                    assert parent==t,k
            for k,t in data.items():table[k].extend(t)
            table["runs"].append(dict(seed=i,arm=a,steps=z["steps"],exam=x["stamp"],repeat=sha(path/"repeat.json"),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
                temp=max(x["temp"],y["temp"]),peak=max(x["peak"],y["peak"]),
                deck=z["challenge"],**z["model"],scripts=pin(z["code"]),**{k:pin(t)for k,t in data.items()}))
            attempts.extend(examine(i,a,z,lex,pool))
        prior={x["signature"]:x["card"]for x in run.rows("stories","playroom")if x["seed"]==i and x["card"]}
        old=sorted(set(pool)&set(prior))
        new=sorted(set(pool)-set(prior))
        random.Random(37942282+71*i).shuffle(new)
        order=new+old
        index={key:n for n,key in enumerate(order,1)}
        cards=[dict(card=index[s],**pool[s])for s in new]
        for r in attempts:r["card"]=index.get(r["signature"],0)
        dest=run.place(h,i,run.CONTROL).parent/f"cards{i}.jsonl"
        assert dest==dest.resolve()
        raw="".join(json.dumps(v,ensure_ascii=True,separators=(",",":"))+"\n"for v in cards)
        if not dest.exists():
            with dest.open("x",encoding="ascii",newline="")as writer:writer.write(raw)
        assert raw.encode()==dest.read_bytes()
        pack=dict(seed=i,n=len(cards),cards=pin(cards),full=len(order),old=len(old),source=pin(attempts))
        table["packs"].append(pack)
        table["stories"].extend(attempts)
        print("CROSSDRAFT",i,len(cards),pack["cards"],flush=True)
    table.update(check.total(**table))
    for k,b in table.items():
        for j in range(0,len(b),432):output(f"crossdraft_{k}_{j//432+1:03d}.csv",b[j:j+432])
    check.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
