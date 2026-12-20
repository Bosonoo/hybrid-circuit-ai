"""Controlled recombinations of two held, already reported vocabularies."""
from pathlib import Path
import sys
import random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quarters_cases as original
import weftr_exam as unusual
from book_train import signature

BITS=("values","intro","revision","question","delay")
STUDY=("main",*BITS,"wording","novel")


def swap(which):
    assert which in STUDY
    if which=="novel":
        return set(BITS)
    if which=="wording":
        return set(BITS[1:])
    if which=="main":
        return set()
    return {which}


def panel(which):
    changes=swap(which)
    rng=random.Random(573109)
    _,base=original.lists()
    extra=unusual.held_values()
    for i in range(48):
        old=original.scene(rng,base,i,True)
        who=old["key"]
        use="values" in changes
        values={k:pool[i] for k,pool in extra.items()} if use else old["actual"]
        alt=extra[who][(i+17)%48] if use else old["change"]
        if "intro" in changes:
            lead=unusual.START[(i%3*2+i//3)%6].format(**values)
        else:
            lead=original.LEADS[4+i%2].format(**values)
        if "delay" in changes:
            filler=unusual.FILL[(i%3+i//3*5)%6]
            delay=(i//6%2)*2
        else:
            filler=old["background"]
            delay=old["delay"]
        for branch in original.BRANCHES:
            new=branch in ("change","unrelated")
            kind="change" if new else branch
            k=who if branch!="unrelated" else old["other"]
            frame=(unusual.UP[kind][i//3%4] if "revision" in changes else original.UPDATES[kind][old["style"]])
            edit=frame.format(key=who,value=alt)
            ask=(unusual.QUESTION[k][i//12] if "question" in changes else original.QUERIES[k][old["question"]])
            truth=alt if branch=="change" else values[k]
            before=(lead,filler,edit) if delay<2 else (lead,edit,filler)
            yield dict(before=before,truth=truth,ask=ask,main=who,read=k,branch=branch,
                       alternative=alt,old=values[k],delay=delay)


def lock():
    data={k:list(panel(k)) for k in STUDY}
    assert data["main"]==list(original.held())
    assert data["novel"]==list(unusual.held())
    for k,rows in data.items():
        assert len(rows)==192 and len({(*r["before"],r["ask"]) for r in rows})==192
        assert all(rows[j]["before"]==rows[j+3]["before"] for j in range(0,192,4))
        for old,row in zip(data["main"],rows,strict=True):
            assert all(old[a]==row[a] for a in ("branch","main","read"))
            assert (old["truth"]!=row["truth"])==("values" in swap(k))
    return signature(data)


if __name__=="__main__":
    print(lock())
