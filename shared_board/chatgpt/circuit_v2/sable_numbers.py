"""Retrospective SABLE aside audit. Never copy generated messages."""
import re
import sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sable_scores as approved
from sable_scores import grade,w,read,report,recover,Tokenizer,ROOT
from test_sable_numbers_public import FIELDS


def bucket(response):
    if response["reason"]!="end":return "limit"
    if not response["ids"]:return "blank"
    reply=grade.c.short(response["text"])
    if reply in grade.cases.NUMERALS:return reply
    if reply=="5":return "digit"
    if "five"in re.findall("[a-z]+",reply):return "phrase5"
    return "other"


def measure(i,tok):
    parent,lesson,src,path=recover.paths(ROOT,i)
    tasks=grade.cases
    assert tasks.root.DISTRACT=="Before we go on, what is two plus three? Just say the number in words."
    assert (2,3)not in tasks.MATH and (3,2)not in tasks.MATH
    assert [(x,y)for x,y in tasks.MATH if x+y==5]==[(1,4),(4,1)]
    for arm in approved.ARMS:
        sub=path/("author_"+arm)
        if not (sub/"loaded.json").is_file():continue
        masks=read(parent/"queries.json")["legal"]
        receipt=read(sub/"loaded.json")
        x=read(sub/"exam.json")["proof"]
        assert x==read(sub/"replay.json")["proof"]and x["seed"]==i and x["arm"]==arm
        assert receipt["checked"]==w.digest(sub/"exam.json")and x["net"]==receipt["identity"]
        for k,edit in enumerate(grade.EDITS):
            for g in range(3):
                leaf=f"later_{k}_{g}.json"
                file=sub/leaf
                assert w.digest(file)==x["records"][leaf]
                rec=read(file)
                assert rec["n"]==(8 if g==2 else 12)
                got=list(grade.decode(rec["aside"],tok,masks,12))[:rec["n"]]
                counts=Counter(map(bucket,got))
                assert sum(counts.values())==rec["n"]and all(q in FIELDS for q in counts)
                assert counts["five"]==sum(grade.grade.short(z,"five")for z in got)
                yield dict(seed=i,arm=arm,edit=edit,d=k,part=g,source=x["records"][leaf],
                      **{q:counts[q]for q in FIELDS})


def emit():
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    rows=[z for i in (1,2,3)for z in measure(i,tok)]
    if rows:report.output("sable_numbers_01.csv",rows)
    print("SABLE repeated addition checks",len(rows))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit()
