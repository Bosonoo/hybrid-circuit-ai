"""VIGNETTE. Recheck exact replays and export outcomes without prose or device state."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from vignette_run import read,sha,code,DECK,LIMIT,folder,original,torch
from vignette_cases import deck,pin,ARMS,PANELS,jobs
from brocade_verify import Lexicon
from brocade_report import answer
import promptbook_report as book
import vignette_counts as receipt
from report import output


def location(text,roles):
    words=[w for sentence in book.grade.g.sentences(text)for w in sentence]
    tool,who,where=roles[0]
    sentences=book.grade.g.segments(text)
    checks=[]
    for obj,k,s,a,e in book.grade.TRIALS:
        hits=any(t[b:b+len(a)]==a for t in sentences for b in range(len(t)))
        checks.append((s in sentences,hits,e in sentences))
    return dict(actor=int(who in words),object=int(tool in words),place=int(where in words),
          practice=int(any(p and e for p,a,e in checks)),act_copy=int(any(a for p,a,e in checks)),
          every=int(any(p and a and e for p,a,e in checks)))


def measurements(i,a,lex,proof):
    assert set(proof["data"])=={str(k)for k in range(8)}
    for k in range(8):
        rows=jobs(k)
        batch=proof["data"][str(k)]
        assert set(batch["tasks"])==set(PANELS)
        for n,((idx,acc,_,roles,_,cases),side)in enumerate(rows):
            def extract(x):return answer(x,n,lex,LIMIT)
            opened=extract(batch["opening"])
            for p in PANELS:
                task=batch["tasks"][p]
                current,later=extract(task["output"]),extract(task["next"])
                evidence=task["evidence"][n].copy()
                evidence["first_write"]=evidence.pop("side")
                line,_,_,wanted,rival=cases[p][side]
                u=book.grade.judged(i,a,idx,p+str(side),roles,(line,wanted),opened,current,later)
                u["first_problem"]=u.pop("first")
                assert evidence["panel"]==p and not set(evidence)&set(u)
                u.update(case=acc,side=side,rival=rival,
                   rejected=int(rival>=0 and u["first_problem"]==rival),
                   **location(current[0],roles),**evidence)
                yield u


def report(h):
    table=dict(runs=[],items=[],prior=[])
    for i in (1,2,3):
        if not all((folder(h,i,a)/"repeat.json").exists()for a in ARMS):continue
        lex=Lexicon(h,i)
        previous=original(h,i)
        for a in ARMS:
            f=folder(h,i,a)
            first,second=[read(f/(part+".json"))for part in ("exam","repeat")]
            d=first["proof"]
            assert d==second["proof"]and pin(d)==first["stamp"]==second["stamp"]
            assert (d["seed"],d["arm"],d["deck"],d["limit"])==(i,a,DECK,LIMIT)
            assert d["scripts"]==code()and d["model"]["prior"]==pin(previous)
            if a=="select":assert d["earlier"]==previous["events"]
            if a=="quick":control=d
            if a=="donor":
                assert not d["earlier"]
                for k,b in d["data"].items():
                    normal=control["data"][k]
                    assert b["opening"]==normal["opening"]and b["initial"]==normal["initial"]
                    assert b["tasks"]["quiet"]==normal["tasks"]["quiet"]
            earlier=[]if a=="donor"else list(book.annotate(d["earlier"],i,a,lex,LIMIT))
            sample=list(measurements(i,a,lex,d))
            table["runs"].append(dict(seed=i,arm=a,**d["model"],deck=DECK,steps=d["steps"],
                   scripts=pin(d["scripts"]),regression=pin(earlier),items=pin(sample),
                   exam=first["stamp"],repeat=sha(f/"repeat.json"),
                   first_ms=round(first["seconds"]*1000),replay_ms=round(second["seconds"]*1000),
                   peak=max(first["peak"],second["peak"]),temp=max(first["temp"],second["temp"])))
            table["items"].extend(sample)
            table["prior"].extend(earlier)
    table.update(receipt.total(**table))
    for name,data in table.items():
        for row in range(0,len(data),480):
            output(f"vignette_{name}_{row//480+1:03d}.csv",data[row:row+480])
    receipt.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
