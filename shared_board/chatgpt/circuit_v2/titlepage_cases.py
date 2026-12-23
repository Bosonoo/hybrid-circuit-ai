"""TITLEPAGE controlled choices on the held CHAPBOOK exercises.

Only this examiner constructs alternatives. A forced prefix does not earn
a free writing score. The two variants share every prior answer piece.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chapbook_fiction as stories
from chapbook_data import alphabet,questions
from seafold_wire import stamp


FORKS=("person","problem","tool")
SHIFT=(1,3,3)
FRAME="Before leaving, {} reached for the {}."


def sheet(tok,form,j,practice=False):
    b=stories.book
    def world(d):
        if not practice:return b.scenario(form,j,d)
        places=((j+1)%12,(j+3)%12)
        return b.state(j,d,places),b.setting(j,d,places,0)+" "+b.PRACTICE[2]
    tasks=[world(d)for d in range(4)]
    q=[[0,1,*tok(line),3,2]for _,line in tasks]
    people=[z["name"]for z,_ in tasks]
    tools=[z["index"]for z,_ in tasks]
    copies=[tok(stories.write(701603+j,z,j%12))for z,_ in tasks]
    held=[tok(FRAME.format(z["hero"],z["tool"]))for z,_ in tasks]
    rows=[]
    for name,k in zip(FORKS,SHIFT,strict=True):
        answers=held if name=="tool"else copies
        for d in range(4):
            x,y=answers[d],answers[d^k]
            m=next(n for n,(u,v)in enumerate(zip(x,y))if u!=v)
            assert x[:m]==y[:m] and min(x[m],y[m])>=8
            other=k^2
            assert sorted((k,other))==[1,3]
            need=people if name=="person"else tools
            assert need[d]!=need[d^k] and need[d]==need[d^other]
            assert people[d]==people[d^3] and tools[d]==tools[d^1]
            # Rightmost input is either the assistant boundary or
            # the last SHARED piece, never the piece being judged.
            prefix=q[d]+x[:m]
            rows.append(dict(form=form,j=j,d=d,kind=name,held=int(j>=10),change=k,
                before=m,query=stamp(q[d]),context=stamp(x[:m]),key=stamp([x[m],y[m]]),
                person=people[d],tool=tools[d],alt_person=people[d^1],alt_tool=tools[d^3],
                correct=x[m],other=y[m],previous=prefix))
    assert len(rows)==12
    return q,rows


def check(h):
    tok=alphabet(h)
    source,unused=questions(tok)
    for form in stories.FORMS:
        for j in range(stories.N):
            q,rows=sheet(tok,form,j)
            for d in range(4):assert q[d]==source[form][d][j]
            for n,r in enumerate(rows):
                donor=rows[n^r["change"]]
                assert donor["context"]==r["context"] and donor["other"]==r["correct"]
                assert r["previous"][:len(q[r["d"]])]==q[r["d"]]
                assert r["correct"]!=r["other"] and max(r["correct"],r["other"])<4096
    return tok
