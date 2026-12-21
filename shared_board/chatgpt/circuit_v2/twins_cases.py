"""TWINS. Lock subsequent owner requests before a double opening is scored."""
from coda_cases import ASIDE,UPDATE,NEXT,CHAT,OBJECTS,ENDS
from surprise_cases import SIZE,RESERVE,cases,sig,streams

ARMS=("parent","held","reset")


def exam(h):
    original,stamp=cases(h)
    group=original[SIZE:]
    assert len(group)==RESERVE==8
    cards=[]
    for j,x in enumerate(group):
        alt=group[j^4]["hero"]
        assert alt!=x["hero"]
        rival=(j+1)%4
        fill=dict(x=alt,d=OBJECTS[rival])
        # Same words on both draws. Contents of either answer play no part
        # in the selection of the second object or the question.
        row=dict(index=x["index"],salt=x["salt"],hero=x["hero"],write=x["open"],
                 changed=alt,second=rival,check=NEXT[1][j%4],
                 read=CHAT[1][(j//2)%2],quiet=x["cancel"],
                 aside=ASIDE[1][j%2].format(**fill),
                 change=UPDATE[1][j%2].format(**fill))
        assert all(0<len(row[k])<=68 for k in ("write","check","read","quiet","aside","change"))
        assert all(s not in x["open"].lower().split() for s in OBJECTS)
        cards.append(row)
    roots=[streams(i,SIZE+j) for i in (1,2,3) for j in range(RESERVE)]
    return cards,dict(panel=sig(cards),source=sig(stamp),draws=sig(roots),
                     endings=sig(ENDS),objects=sig(OBJECTS))


def number(r,text):
    for k,key in enumerate(OBJECTS):
        if text==r["hero"]+" found the "+key+".":
            return k
    return -1


def line(r,k):
    if not 0<=k<len(OBJECTS):
        raise ValueError("unusable discovery")
    return r["hero"]+ENDS[k]


def appended(old,field,sent,entered):
    # The application receives the actual completed field on Return.
    return old+("\n" if old else "")+entered if field==0 and sent else old
