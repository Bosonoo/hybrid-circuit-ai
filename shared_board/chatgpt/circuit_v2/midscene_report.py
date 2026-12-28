"""MIDSCENE. Re-evaluate teacher-free text and compare both visit orders."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midscene_read as run
import midscene_counts as count
from plotpoint_report import command,annotate,challenge,pin,read,sha,Lexicon,DECK,LIMIT,output
from brocade_report import answer
from brocade_counts import content,sentences,short
from foundry_grade import ACTION,EVENTS,c,words
from playhouse_visits import answer as old


def phys(i,a,z,lex):
    assert z["tests"]==run.plan(i)
    for g,(p,ids,n,size)in zip(z["physical"],run.batches(i),strict=True):
        assert (g["panel"],g["ids"],g["count"],len(g["turns"]))==(p,ids,n,size)
        role=run.tests(i,p)
        for k,tm in enumerate(g["turns"]):
            assert tm["cue"]==pin([role[j]["turns"][k][1]for j in ids])
        for index,j in enumerate(ids[:n]):
            t=role[j];who=t["roles"][0]
            for k,tm in enumerate(g["turns"]):
                text,pieces,end,attempt,route,bad=answer(tm["answer"],index,lex,LIMIT)
                name,question=t["turns"][k][:2]
                quiet=name in ("account","aside","stop")
                story=name=="story"
                if p=="plain"and name=="place":right=short((text,pieces,end),t["roles"][1][2])
                else:right=old(t,name,text,end)
                score=dict(fields=0,event=0,outcome=0,game=0,effect=0)
                if story:
                    record=content(text,t["roles"],t["panel"]=="goal",(set(),set()),end)
                    assert right==record["story"]
                    lines=[tuple(w.lower()for w in l)for l in sentences(text)]
                    move=any(words(c.text(s,who))in lines for s in ACTION)
                    effect=any(words(e.result)in lines for e in EVENTS)
                    score=dict(fields=record["fields"],event=record["event"],outcome=record["outcome"],
                                game=int(move),effect=int(effect))
                yield dict(seed=i,arm=a,panel=p,j=j,k=k,turn=name,question=pin(question),
                         role=pin(t["roles"]),batch=tm["state"],produced=pin(pieces),attempt=pin(attempt),
                         route=pin(route),ended=int(end),amount=len(pieces),bad=bad,quiet=int(quiet),
                         unsolicited=int(quiet and bool(pieces)),correct=int(right),story=int(story),**score)


def report(h):
    table=dict(runs=[],items=[],prior=[],orders=[],hands=[],tools=[])
    for i in (1,2,3):
        if not all((run.place(h,i,a)/"repeat.json").exists()for a in run.ALL):continue
        lex=Lexicon(h,i)
        for a in run.ALL:
            path=run.place(h,i,a)
            x,y=[read(path/(v+".json"))for v in ("exam","repeat")]
            z=x["proof"]
            assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
            assert (z["seed"],z["arm"],z["deck"],z["limit"])==(i,a,DECK,LIMIT)and z["code"]==run.code()
            ref=run.confirm(h,i,a)
            assert pin(ref)==z["model"]["control"]
            timing=dict(seed=i,arm=a,steps=z["steps"],exam=x["stamp"],repeat=sha(path/"repeat.json"),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
                temp=max(x["temp"],y["temp"]),peak=max(x["peak"],y["peak"]))
            observations=list(phys(i,a,z,lex))
            table["hands"].append(dict(**timing,model=z["model"]["model"],script=pin(z["code"]),
                 suite=z["tests"],control=pin(ref),tools=pin(observations)))
            table["tools"].extend(observations)
            if a==run.CONTROL:
                assert z["model"]["model"]==ref["model"]["model"]and z["data"]is z["earlier"]is None
                continue
            items=list(command(i,a,z,lex,ref))
            prior=list(annotate(z["earlier"],i,a,lex,LIMIT))
            orders=list(challenge(i,a,z,lex))
            table["orders"].extend(orders)
            table["runs"].append(dict(**timing,deck=DECK,**z["model"],scripts=pin(z["code"]),
                 orders=pin(orders),items=pin(items),earlier=pin(prior)))
            table["items"].extend(items)
            table["prior"].extend(prior)
    table.update(count.total(**table))
    for name,data in table.items():
        for at in range(0,len(data),432):
            output(f"midscene_{name}_{at//432+1:03d}.csv",data[at:at+432])
    count.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
