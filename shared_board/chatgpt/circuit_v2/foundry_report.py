"""FOUNDRY. Assemble replayed autonomous outputs without exporting text."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foundry_read as chosen
import foundry_counts as count
from foundry_cases import deck,pin,TRIALS
from foundry_grade import judge
from foundry_read import read,sha,DECK,ALL,LIMIT
from brocade_report import answer
from brocade_verify import Lexicon
from promptbook_report import annotate
from report import output
from loom_counts import rows


def material(i,a,lex,d):
    assert set(d)==set(map(str,range(8)))
    for k in range(8):
        v=d[str(k)]
        assert set(v["cases"])==set(TRIALS)
        for n,z in enumerate(deck()[k*12:k*12+12]):
            def unpack(q):return answer(q,n,lex,LIMIT)
            opening=unpack(v["opening"])
            for p in TRIALS:
                task=v["cases"][p]
                more=[unpack(y)for y in task["prefix"]]
                assert len(more)==int(p=="split")
                if p!="split":assert task["initial"]==v["before"]
                out=unpack(task["output"])
                after=unpack(task["next"])
                yield dict(seed=i,arm=a,j=k*12+n,**judge(out,after,[opening,*more],z,p))


def report(h):
    table=dict(runs=[],items=[],prior=[])
    for i in (1,2,3):
        if not all((chosen.place(h,i,a)/"repeat.json").exists()for a in ALL):continue
        lex=Lexicon(h,i)
        for a in ALL:
            path=chosen.place(h,i,a)
            x,y=[read(path/(v+".json"))for v in ("exam","repeat")]
            z=x["proof"]
            assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
            assert (z["seed"],z["arm"],z["deck"],z["limit"])==(i,a,DECK,LIMIT)
            assert z["code"]==chosen.code()
            items=list(material(i,a,lex,z["data"]))
            prior=list(annotate(z["earlier"],i,a,lex,LIMIT))
            table["runs"].append(dict(seed=i,arm=a,deck=DECK,**z["model"],source=pin(z["code"]),
                items=pin(items),earlier=pin(prior),steps=z["steps"],exam=x["stamp"],repeat=sha(path/"repeat.json"),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
                temp=max(x["temp"],y["temp"]),peak=max(x["peak"],y["peak"])))
            table["items"].extend(items)
            table["prior"].extend(prior)
    table.update(count.total(list(rows("fits","foundry")),list(rows("steps","foundry")),**table))
    for name,data in table.items():
        for at in range(0,len(data),432):
            output(f"foundry_{name}_{at//432+1:03d}.csv",data[at:at+432])
    count.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
