"""FOURCORNERSR. Isolated instances of the original programs with a fresh design.

Use the command sequence in FOURCORNERSR_DRAWS.md. This is a CPU study.
Call one operation per new process. Do not reuse old model directories.
"""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fourcorners_cases as old

KEY="023e06c398c6696e3aa3ea0110f82ccce1c526cb"
PREFIX="fourcornersr_"
DESIGN="1f0f60ba281bfc42d4157df3995ab847c8eda0147956eebe65c7f6f1ecebb14b"
PRIOR=old.TABLES+old.STARTS+old.old.TABLES+old.old.STARTS+old.parent.TABLES+old.parent.STARTS


def design():
    # Use a private module instance, leaving the original generator and
    # all its function caches untouched. No code is evaluated from data.
    c=old.private("fourcorners_cases")
    c.KEY=KEY
    c.PREFIX="v2fourcornersr31"
    assert not c.assignment.cache_info().currsize and not c.design.cache_info().currsize
    c.initial=c.private("factortable_cases")
    c.initial.TABLES=tuple(c.seed("table",i)for i in range(100))
    c.STARTS=tuple(c.seed("start",i)for i in range(3))
    c.TABLES,c.SKIPS,c.BLOCKS=c.select(c.initial)
    assert len(set(PRIOR+c.STARTS+c.TABLES))==24
    c.initial.TABLES=c.variant.TABLES=c.TABLES
    c.initial.STARTS=c.variant.STARTS=c.STARTS
    c.full=c.initial.full
    assert set(c.order()).isdisjoint(old.order())
    assert c.principal_masks()==old.principal_masks()
    return c


def show(c):
    print("Skipped",c.SKIPS)
    print("Starts",c.STARTS)
    print("Mask digest",c.signature(c.principal_masks()))
    for t,blocks,assignment,decks in c.design():
        index=next(j for j in range(100) if c.seed("table",j)==t)
        print("Draw",index,t,c.seed("block",index),c.seed("label",index))
        for block,group in zip(blocks,c.assignment(t)[3],strict=True):
            print(*block,"practice",*group)
        print("Assignment",assignment)
        print("Decks",decks)
    print("Design digest",c.signature(c.design()))


def trainer(c):
    tr=c.private("fourcorners_train")
    tr.cases=c
    tr.DESIGN=DESIGN
    engine=tr.engine
    def setup():
        module=engine()
        base=module.make
        def make(job):
            cfg,*rest=base(job)
            cfg["replication"]="FOURCORNERSR"
            cfg["scripts"]["fourcornersr"]=c.filehash(HERE/"fourcornersr.py")
            return (cfg,*rest)
        module.make=make
        return module
    tr.engine=setup
    tr.freeze()
    return tr


def examiner(c,tr):
    ex=c.private("fourcorners_exam")
    ex.c,ex.training=c,tr
    module=ex.examiner()
    module.PREFIX=PREFIX
    return module


def scorer(c,tr):
    m=c.private("fourcorners_scores")
    m.c,m.training=m.core.c,m.core.training=c,tr
    m.PREFIX=m.core.PREFIX=PREFIX
    return m


def traverse(c):
    m=c.private("fourcorners_enumerate")
    m.c=m.ind.c=c
    m.PREFIX=m.ind.PREFIX=PREFIX
    return m


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("use isolated Python with assertions enabled")
    c=design()
    if len(sys.argv)<2:
        raise SystemExit("choose design, train, examine, score or enumerate")
    command=sys.argv.pop(1)
    if command=="design":
        show(c)
    else:
        t=trainer(c)
        if command=="train":
            t.main()
        elif command=="examine":
            examiner(c,t).main()
        elif command=="score":
            scorer(c,t).main()
        elif command=="enumerate":
            traverse(c).main()
        else:
            raise SystemExit("unrecognized operation")
