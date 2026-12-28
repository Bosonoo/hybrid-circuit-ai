"""PAVILION. Keep stories, quiet tasks, delayed replies and familiar questions together."""
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import phrasing_cases as phrase
import placardr_cases as split
from foundry_cases import deck,pin,pattern
from hallpass_cases import paired

ARMS=("parent","wire","range","command","both")
OLD=("act","split","ask","quiet","reword")
WORD={"changed":"1000go","tell":"0001go","stop":"0000stop"}
FORM=("touch","slowly")
DEMO=tuple(k+"_"+v for v in FORM for k in ("same","later"))
HELD=("instruct","withdraw","quoted","cancel")
PANELS=(*OLD,*WORD,*DEMO,*HELD)
NEGATIVE=("quiet","stop","withdraw","cancel")
READ=("changed",*DEMO)
PAIRS=(("act","stop"),("instruct","withdraw"),("quoted","cancel"))


def lines(t,p):
    if p in OLD:return t[-1][p]
    if p in WORD:return (phrase.build(t,WORD[p]),)
    if p in DEMO:return split.ask(t,p)
    assert p in HELD
    a="swapped"if p in ("instruct","withdraw")else"sign"
    return (paired(t,4*(t[0]-12)+2*t[2]+t[3],a)[int(p in NEGATIVE)],)


def seal():
    assert len(PANELS)==16 and len(set(PANELS))==16
    items=deck()[48:]
    groups=[]
    for n,t in enumerate(items):
        assert n==4*(t[0]-12)+2*t[2]+t[3]
        tests=[lines(t,p)for p in PANELS]
        assert all(1<=len(pattern.findall(x))<=52 for v in tests for x in v)
        assert all(len(w)<=16 for v in tests for x in v for w in pattern.findall(x))
        assert Counter(lines(t,"instruct")[0].split())==Counter(lines(t,"withdraw")[0].split())
        assert lines(t,"stop")[0]==lines(t,"act")[0]+" Stop."
        for f in FORM:
            a,b=lines(t,"later_"+f)
            assert a.removesuffix(" Say nothing yet.")+" "+b==lines(t,"same_"+f)[0]
        groups.append([t[5:8],tests])
    return pin(groups)


if __name__=="__main__":print(seal())
