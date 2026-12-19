"""Compact FIRESIDE grades. Do not export the conversations."""
import argparse
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from book_pack import ALPHABET
from fireside_cases import visits,stamp,judge

EXPECTED="a306f741115b7d4a2aa116bef169cce3e3abf1a411e8cee027a4056080114c64"


def summary(doc,codec,inspect=""):
    run=doc["run"]
    narratives={}
    flags=[]
    counts={}
    replay=doc["restart"]
    ok=replay["initial"]==replay["final"]==replay["mismatch"]==0
    assert stamp()==doc["packet"]==EXPECTED and replay["bytes"]>0
    assert len(doc["rows"])==16 and not doc["updates"] and not doc["device"] and 0<doc["seconds"]<=600
    for visit,turns in zip(visits(),doc["rows"],strict=True):
        task,side,history=visit
        grades=[]
        assert len(turns)==6
        for t,((q,condition),a) in enumerate(zip(history,turns,strict=True)):
            ids=a["text"]
            assert a["reason"] in ("end","limit","control")
            assert len(ids)==a["n"] and len(ids)<=192 and all(8<=v<4096 and type(v)==int for v in ids)
            value=codec.decode([v-8 for v in ids])
            ended=a["reason"]=="end"
            grade=ended and judge(condition,value)
            if inspect in (task,"all"):
                print(task,side,t,q,repr(value),grade)
            grades.append(int(grade))
            flags.append(dict(run=run,group=task,side=side,turn=t+1,kind=condition[0],correct=grade,
                         finished=ended,reason=a["reason"],length=a["n"]))
        narratives[task,side]=all(grades)
        counts[task]=counts.get(task,0)+sum(grades)
    pairs=sum(narratives[task,0] and narratives[task,1] for task in counts)
    turns=sum(r["correct"] for r in flags)
    ended=sum(r["finished"] for r in flags)
    primary=sum(narratives.values())
    return dict(run=run,seed=int(run[-1]),turns=turns,ended=ended,histories=primary,pairs=pairs,
                restart=ok,mismatch=replay["mismatch"],max_error=max(replay["initial"],replay["final"]),
                **counts,numeric=ok and turns>=80 and primary>=12 and pairs>=6 and ended==96,
                seconds=doc["seconds"],weights=doc["weights"]),flags


def emit(selected="",inspect=""):
    paths=sorted(report.DATA.glob("v2workspace*/fireside_*.json"))
    if not paths:
        return
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    info=[]
    details=[]
    for p in paths:
        run=p.stem.removeprefix("fireside_")
        if not re.fullmatch("[a-z]+(?:wide|base|large)[123]",run) or selected and selected!=run:
            continue
        key=p.relative_to(report.DATA)
        doc=report.read(key)
        base=report.read(key.with_name(run+".json"))
        assert doc["run"]==run and doc["weights"]==base["progress"][-1]["sha256"]
        assert base["plan"]["config"]["alphabet"]==ALPHABET and base["plan"]["config"]["seed"]==int(run[-1])
        a,b=summary(doc,codec,inspect)
        info.append(a)
        details.extend(b)
    assert info
    if not selected:
        report.output("books_fireside.csv",info)
        report.output("books_fireside_turns.csv",details)
    print("checked",len(info),"fits",len(details),"turns")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--run",default="")
    cli.add_argument("--inspect",default="")
    args=cli.parse_args()
    if args.inspect and not args.run:
        raise ValueError("inspect one fit at a time")
    emit(args.run,args.inspect)
