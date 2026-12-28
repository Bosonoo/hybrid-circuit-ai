"""SWITCHPLATELIVE. Verify free writers against the original parents and save only aggregate-safe rows."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchplate_live as live
import switchplate_live_counts as count
from foundry_report import pin,read,sha,Lexicon,annotate,material,output,deck,LIMIT,DECK


def contact(lex,tape,ref,metrics):
    def exact(output,target):
        goal=[*lex.ids(target),3]
        assert len(goal)<=5
        return int(output[:len(goal)]==goal)
    y=[exact(tape[k*5:k*5+5],ref[k])for k in range(3)]
    good=int(all(y))
    return dict(tool_contact=y[0],holder_contact=y[1],site_contact=y[2],internal=good,
       answer_given=good*metrics["correct"],facts_given=good*metrics["facts"],story_given=good*metrics["strict"])


def recount(i,a,z,lex):
    for stamped in material(i,a,lex,z["data"]):
        block,n=divmod(stamped["j"],12)
        state=z["data"][str(block)]["cases"][stamped["panel"]]["output"]
        truth=deck()[stamped["j"]][6][0]
        obs=contact(lex,state["lexical"][n],truth,stamped)
        yield dict(**stamped,**obs,active=int(state["read"][n]>0.),protect=int(state["hold"][n]>0.))


def report(h,reader=live,prefix="switchplatelive"):
    table=dict(runs=[],items=[],prior=[])
    for i in (1,2,3):
        if not all((reader.place(h,i,a)/"repeat.json").exists()for a in reader.ALL):continue
        lex=Lexicon(h,i)
        for a in reader.ALL:
            path=reader.place(h,i,a)
            x,y=[read(path/(v+".json"))for v in ("exam","repeat")]
            z=x["proof"]
            assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
            assert (z["seed"],z["arm"],z["deck"],z["limit"])==(i,a,DECK,LIMIT)
            assert z["code"]==reader.code()
            assert pin(live.reference(h,i,a))==z["model"]["control"]
            items=list(recount(i,a,z,lex))
            prior=list(annotate(z["earlier"],i,a,lex,LIMIT))
            table["runs"].append(dict(seed=i,arm=a,deck=DECK,**z["model"],scripts=pin(z["code"]),
                items=pin(items),earlier=pin(prior),steps=z["steps"],exam=x["stamp"],repeat=sha(path/"repeat.json"),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
                temp=max(x["temp"],y["temp"]),peak=max(x["peak"],y["peak"])))
            table["items"].extend(items)
            table["prior"].extend(prior)
    table.update(count.total(**table))
    for name,data in table.items():
        for at in range(0,len(data),432):
            output(f"{prefix}_{name}_{at//432+1:03d}.csv",data[at:at+432])
    count.verify(prefix)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
