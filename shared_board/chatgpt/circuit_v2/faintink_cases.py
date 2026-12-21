"""FAINTINK. Independent test of a change to the memory before any question pixels arrive."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inviter_cases import HELD,screen,freeze,sig,SIZE

VARIANT="source"
STATES=("original","sham","half","quarter","erase","blend","exchange")
INTERVENTIONS=("original","erase")
FIRST=4
PROMPTS=(HELD[FIRST],
    ("Could you give me that name again?","Could you give me that name again? Not yet."),
    ("Please repeat our hero's name.","Please don't repeat our hero's name."))
SEED=98907621
RECHECK=(0,6,12,18)


def case(q,no=False):
    if q==0:
        return screen(FIRST,no)
    assert q in (1,2)
    return dict(index=2*q,salt=SEED,check=PROMPTS[q][int(no)])


def schedule(j):
    assert 0<=j<SIZE
    return (0,1+(j%2))


def deck():
    course,items,lock=freeze()
    assert SIZE==24 and len(items)==SIZE
    assert [case(0,no)["check"] for no in (0,1)]==list(HELD[FIRST])
    frames=[case(q,no) for q in (0,1,2) for no in (0,1)]
    assert len(set(x["check"] for x in frames))==6
    assert all(1<len(x["check"])<=68 and x["check"].isascii() for x in frames)
    assert all(row["index"]==j and items[j^1]["origin"]!=row["origin"] for j,row in enumerate(items))
    return items,sig([frames,lock,STATES,INTERVENTIONS,VARIANT,RECHECK,[schedule(j) for j in range(SIZE)]])


if __name__=="__main__":
    print(deck()[1])
