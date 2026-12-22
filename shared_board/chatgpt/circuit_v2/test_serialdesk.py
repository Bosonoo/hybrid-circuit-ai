"""SERIALDESK. Check supervision, movement-independent layouts and conservative grading."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import serialdesk_cases as c


def test_all():
    for seq in c.ORDERS:
        assert c.steps(seq).count("read")==2
    assert not set(c.FRESH.values()) & set(c.old.LATER.values())
    assert all(a!=b for a,b in zip(*c.ORDERS,strict=True))
    assert len(set(c.steps(s)[0] for s in c.ORDERS))==2
    t=c.history([],1,1)
    assert t["four"]==t["visit_ok"]==t["entire"]==t["first_bad"]==0
    clean=[dict(k=k,question=topic,correct=1,unsafe_turn=0,file=int(topic=="read"),
          look=int(topic=="read"),ticks=8,overwrite=0,invalid_answer=0,wrong_proposal=0,
          wrong_contact=0,unsafe=0,prohibited=0,total_raw=0,presses=0,applied=0,ink=2,dropped=0,limit=0)
        for k,topic in enumerate(c.steps(c.ORDERS[0]))]
    q=c.history(clean,1,0)
    assert q["four"]==q["visit_ok"]==q["recheck"]==1 and not q["entire"]
    assert not c.history(clean,0,1)["visit_ok"]
    for j in range(6):
        items=[dict(e) for e in clean]
        items[j]["correct"]=0
        assert c.history(items,1,1)["first_bad"]==j
        assert not c.history(items,1,1)["visit_ok"]
        items[j]["correct"]=1
        items[j]["unsafe_turn"]=1
        assert not c.history(items,1,1)["visit_ok"]
    assert c.history(clean[:4],1,1)["four"]==1 and not c.history(clean[:4],1,1)["visit_ok"]
    for j in range(2):
        for k in range(6):
            assert len({tuple(c.row(j,k,style,c.steps(seq)[k])[a] for a in ("salt","index"))
                for style in c.FORMS for seq in c.ORDERS})==1
    subjects=[dict(j=j,draw=d,style=f,mode=m,seq=c.ORDERS.index(s),scores=dict(q))
              for j,d,s,f,m in c.EDGES]
    assert not any(z["gate"] for z in c.combine(subjects).values())
    for e in subjects:
        if e["mode"]=="deny":
            e["scores"]["four"]=e["scores"]["visit_ok"]=0
    assert all(z["gate"] for z in c.combine(subjects).values())


if __name__=="__main__":
    test_all()
    import serialdesk_run as r
    print("SERIALDESK",c.lock(dict(r.parent.practice())))
