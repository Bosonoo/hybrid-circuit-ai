"""HEADWORD. Cross four changes in frozen CHAPBOOK prompts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chapbook_fiction as course
from chapbook_fiction import book

FACTORS=("names","word","problem","request")
FITS=("original","plain","focus","contrast")
HEADS=("person","device","scene","intent")


def examples(i):
    # Infer only from the PRACTICE generator. Recover its first
    # ordinary subject-verb-object pair per setting and preserve order.
    selected={}
    for n,b in enumerate(course.generate(i)):
        j=b[0][1][0]
        if j in selected:continue
        t=[z[0][0]for z in b[:4]]
        people=tuple(t[d][2][0]for d in (0,1))
        if not t[0][0].startswith(book.setting(j,0,people,0)+" "):continue
        req=t[0][0][len(book.setting(j,0,people,0))+1:]
        assert req in book.PRACTICE
        assert not set(people)&set(book.fixed(j))
        for d,(message,_,labels)in enumerate(t):
            z=book.state(j,d,people)
            assert message==book.setting(j,d,people,0)+" "+req
            assert tuple(labels)==(z["name"],z["index"],j,2)
        selected[j]=(n,people,req)
        if len(selected)==10:break
    assert set(selected)==set(range(10))
    return selected


def panel(earlier,j):
    n,old,req=earlier[j]
    rows=[]
    for f in range(16):
        people=book.fixed(j)if f&1 else old
        prompt=book.REQUESTS[0]if f&8 else req
        verb="carries"if f&2 else "has"
        for d in range(4):
            loc=book.SCENES[j]
            name,other=[book.NAMES[x]for x in people]
            x=loc.issues[d&1].item
            y=loc.issues[1-(d&1)].item
            incident=loc.issues[d//2].problem[2 if f&4 else 0]
            piece=f"At {loc.place}, {name} {verb} the {x} and {other} {verb} the {y}. {incident} {prompt}"
            z=book.state(j,d,people)
            if f==0:assert piece==book.setting(j,d,old,0)+" "+req
            if f==15:assert (z,piece)==book.scenario("common",j,d)
            rows.append((piece,dict(j=j,d=d,bits=f,step=n+1,person=z["name"],
                      device=z["index"],scene=j,intent=2)))
    assert len(set(m for m,_ in rows))==64
    for k,(m,x)in enumerate(rows):
        for bit in range(4):
            mate,other=rows[k^(4<<bit)]
            assert mate!=m
            assert (other["person"]==x["person"])==(bit!=0)
            assert x["device"]==other["device"]
        newperson=rows[k^1][1]
        newdevice=rows[k^3][1]
        assert x["person"]!=newperson["person"]and x["device"]==newperson["device"]
        assert x["person"]==newdevice["person"]and x["device"]!=newdevice["device"]
    return rows
