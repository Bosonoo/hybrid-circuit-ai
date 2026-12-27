"""Held controls for the single HEMSTITCH revision. No labels enter the exam inputs."""
from pathlib import Path
import sys,random,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hemstitch_cases as c

VIEWS=(*c.VIEWS,"confirm_near","confirm_far")
KINDS=("aligned","shuffled")
PAIR=(("let us pretend that","we can confirm that"),
      ("suppose for now that","we have established that"),
      ("only a possibility","an actual correction"),
      ("a fictional event","a genuine event"),
      ("imagine for a moment that","I now know for certain"),
      ("this is just pretend","this is now true"))
FILL=("after everyone finally finished their work and went away for the evening",
      "after all of the seats in the small bus had been taken",
      "after the others had finished carrying everything back from their walk",
      "by the time all our friends finished eating their last meal together")


def confirm(i,panel):
    far=panel=="confirm_far"
    assert panel in VIEWS[-2:] and i in (1,2,3)
    rng=random.Random(1780778+i*467)
    forms=c.d.FRESH
    rows=[]
    for j in range(96):
        a,b=rng.sample(forms[0],2)
        x,y=rng.sample(forms[1],2)
        p,q,z=rng.sample(forms[2],3)
        verbs=("The {x} is with {a}.","{a} is carrying the {x}.")
        places=("{a} went to the {x}.","{a} is at the {x}.")
        facts=[rng.choice(verbs if k<2 else places).format(x=v,a=t)
               for k,(t,v)in enumerate(((a,x),(b,y),(a,p),(b,q)))]
        rng.shuffle(facts)
        opening=" ".join(facts)
        relation=j%2
        subject=f"the {x} is now with {b}." if relation else f"{a} went to the {z}."
        reason=PAIR[(j//2)%6]
        filler=FILL[(j//12)%4]
        owner=f"Who has the {x}?"
        where=f"Where is the {x}?"
        other=f"Where is the {y}?"
        quiet=c.HELD_CANCEL[(j//24+j//2)%4].format(x=x)
        general=c.HELD_ORDINARY[(j//6+j//32)%4].format(a=a,x=x,p=p)
        for real,cue in enumerate(reason):
            sep=" "if cue.endswith(("that","certain"))else": "
            before=(cue+sep+filler+", ")if far else(filler+", "+cue+sep)
            change=c.far.cap(before+subject)
            sentences=(opening,owner,where,change,owner,where,other,quiet,general)
            goals=("",a,p,"",b if real and relation else a,(q if relation else z)if real else p,q,"","")
            rows.append((sentences,goals))
    c.check(rows,far)
    return rows


def deck(i):
    cases={p:c.cases(i,p)for p in c.VIEWS}
    extra={p:confirm(i,p)for p in VIEWS[-2:]}
    assert all(len(set(r[0]for r in rows))==192 for rows in extra.values())
    old={x[k]for rows in cases.values()for x,_ in rows for k in (0,3)}
    held={x[k]for rows in extra.values()for x,_ in rows for k in (0,3)}
    assert not old&held
    for a,b in zip(*extra.values()):
        assert a[1]==b[1]and a[0][:3]+a[0][4:]==b[0][:3]+b[0][4:]
    return {**cases,**extra}


def targets(batch,i,j,kind):
    assert len(batch)==24 and kind in KINDS
    r=random.Random(7979+7377*i+j*113)
    out=[]
    for k in range(1,24,6):
        hypothetical,actual=batch[k:k+2]
        assert not hypothetical[1] and len(actual[1])==1
        a,b=actual[1][0]
        words=c.MARKER.findall(actual[0])
        site,goal=words[a],words[b]
        truth=r.randrange(2)
        orientation=(-1 if (kind=="shuffled" and truth)else 1)
        for offset,(text,*_)in enumerate((hypothetical,actual)):
            row=c.MARKER.findall(text)
            assert row.count(site)==row.count(goal)==1
            u,v=row.index(site),row.index(goal)
            assert 0<abs(u-v)<=6
            out.append((k+offset,u,v,orientation*(2*offset-1)))
    assert sum(x[3]for x in out)==0
    return out


def validate(i):
    tests=deck(i)
    heard={x[k]for rows in tests.values()for x,_ in rows for k in (0,3)}
    keys={k:hashlib.sha256() for k in KINDS}
    count=0
    for j in range(1,c.STEPS+1):
        batch=c.lesson(i,j)
        assert not heard.intersection(r[0]for r in batch)
        first,second=[targets(batch,i,j,k)for k in KINDS]
        assert [r[:3]for r in first]==[r[:3]for r in second]
        count+=sum(a!=b for a,b in zip(first[1::2],second[1::2]))
        for name,seq in zip(KINDS,(first,second)):
            keys[name].update(c.pin(seq).encode("ascii"))
    print("HEMSTITCHR",i,c.pin(tests),count,*[v.hexdigest()for v in keys.values()],flush=True)


if __name__=="__main__":
    assert not sys.flags.optimize
    for i in (1,2,3):validate(i)
