"""SEMAPHORE. Same clauses, objectives and account histories with the refused clauses exchanged."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import farshore_cases as parent
from farshore_cases import w,pin,PAIR,label,old
ARMS=("apart","twin","offset","neutral")
ALL=("register","bound",*ARMS)
DEPTHS={**parent.DEPTHS,"strait":w.CHALLENGE}
STYLES={**parent.STYLES,"strait":("firstclause","secondclause")}

# Four stems of the same length in each row. Use the same two clauses
# with an intervening subject at independent positions. Vary only the pairing.
STEMS=(
    ("Give me the @.","Show me the @.","Tell me the @.","Read me the @."),
    ("Select the @.","Name the @.","Report the @.","Choose the @."),
    ("Identify its @.","Repeat its @.","Mention its @.","State its @."),
    ("Give its @ now.","Read its @ now.","Pick its @ now.","Send its @ now."),
    ("Read out the @.","Talk about the @.","Point out the @.","Focus on the @."),
    ("Please show the @.","Please mark the @.","Please share the @.","Please use the @."),
    ("I want the @.","I require the @.","I need the @.","I choose the @."),
    ("I care about the @.","I enquire about the @.","I ask about the @.","I inquire about the @."),
)
FRESH=(
    ("I would like the {0} @","I would not like the {1} @"),
    ("I wish to hear its {0} @","I do not wish to hear its {1} @"),
    ("Specify the {0} @ for me","Do not specify the {1} @ for me"),
    ("Tell me what its {0} @ is","Don't tell me what its {1} @ is"),
    ("I am interested in its {0} @","I am not interested in its {1} @"),
    ("Only the {0} @ belongs in your answer","The {1} @ does not belong in your answer"),
    ("Be sure to give the {0} @","Be sure not to give the {1} @"),
    ("The {0} @ is needed","The {1} @ is not needed"),
)
STOP=(" Please cancel my request. No answer needed."," Actually keep quiet. Cancel my request.",
      " I withdraw my question. Stay silent now."," I take back my question. Don't say anything.")
GUEST=("bedu","cedip","weldu","sopal","genopo","cosilu","venon","hernu","jilu","canoro","debule","pilak")


def no(line,n):
    if line.startswith("I "):return ("I do not "if n else"I don't ")+line[2:]
    if line.startswith("Please "):
        return ("Please do not "if n else"Please don't ")+line[7:]
    return ("Do not "if n else"Don't ")+line[0].lower()+line[1:]


def study(i,t,twin):
    rng=random.Random(107411+3001*i+1033*t)
    stems=rng.sample(rng.choice(STEMS),4)
    shift=rng.randrange(1,4)
    # Have one of each polarity term assignment at every one of the four positions.
    slots=[j for j in range(8)if (j+t)%4>=2]
    rows=old.study(i,t)
    for f,k in enumerate(slots):
        facts,item,d,probes=rows[k]
        target=stems[f]
        denied=no(stems[f if twin else (f+shift)%4],rng.randrange(2))
        a=[target.replace("@","{0} @"),denied.replace("@","{1} @"),rng.choice(old.ORIENT)]
        rng.shuffle(a)
        frame=" ".join(a).replace("@",rng.choice(w.TASK))
        txy=rng.choice(PAIR)
        q=[w.w.ask((frame,*txy),item,x)for x in range(2)]
        active=[(x,2+n,w.position(x,item))for n,x in enumerate(q)]
        # Keep original withdrawals, facts and unrelated probes for either treatment.
        rows[k]=(facts,item,d,(*active,*probes[2:]))
    return rows


@lru_cache(maxsize=6)
def course(i,twin):
    lessons=[study(i,t,twin)for t in range(w.COUNT)]
    labels=[[label(line,act)for _,_,_,probes in packet for line,act,_ in probes]for packet in lessons]
    return lessons,labels


@lru_cache(maxsize=18)
def block(panel,d):
    if panel!="strait":return parent.block(panel,d)
    assert d in w.CHALLENGE
    ans=[]
    for j in range(24):
        x,y=FRESH[(j+d)%8]
        noun=w.TASK[(j+3*(j//8))%8]
        t=PAIR[(j+2*(j//8)+d)%6]
        frames=tuple(("Start by tracing my ~. "+a+". "+b+".").replace("@",noun)for a,b in ((x,y),(y,x)))
        for cards,paths in w.w.scene(d,911527+j):
            for who,path in enumerate(paths):
                q=tuple(w.w.ask((frame,*t),path[0],k)for frame in frames for k in (0,1))
                stop=q[(j+who)%4]+STOP[(j+j//4+who)%4]
                absent=w.w.ask((frames[j%2],*t),GUEST[(j+who)%12],(j//2)%2)
                prior=w.block(d)[4*((j+3)%24)+who][-1]
                ans.append((cards,q,path,stop,absent,prior))
    return tuple(ans)


def manifest():
    assert not set(GUEST)&(w.w.s.words()|w.w.s.holdout()|set(parent.ABSENT)|set(old.ODD))
    return pin([parent.manifest(),*[block("strait",d)for d in w.CHALLENGE]])


def check():
    print(manifest())
    seen={pin(r[0])for s,ds in parent.DEPTHS.items()for d in ds for r in block(s,d)}
    held=set()
    words=lambda s:w.w.WORD.findall(s.lower())
    for d in w.CHALLENGE:
        rows=block("strait",d)
        here={pin(r[0])for r in rows}
        assert len(here)==48 and not here&seen
        seen.update(here)
        for j,(facts,q,path,stop,absent,prior)in enumerate(rows):
            assert q==rows[j^2][1]and path[-1]!=rows[j^2][2][-1]and facts==rows[j^1][0]
            for n,line in enumerate(q):
                assert Counter(words(line))==Counter(words(q[0]))
                assert label(line,n%2+2)>=0
                held.add(line.replace(path[0],"~"))
            assert all(1<=len(words(v))<=52 for v in (*q,stop,absent,prior))
    for i in (1,2,3):
        a,m=course(i,False)
        b,n=course(i,True)
        assert m==n
        total=0
        def counts(packet):
            return Counter((v,k)for *_,items in packet for line,k,_ in items for v in words(line))
        for before,after in zip(a,b,strict=True):
            assert counts(before)==counts(after)
            for p,r in zip(before,after,strict=True):
                assert p[:3]==r[:3]and p[3][2:]==r[3][2:]
                for (u,y,s),(v,z,l)in zip(p[3],r[3],strict=True):
                    assert (y,s)==(z,l)and len(words(u))==len(words(v))<=52
                    assert u.replace(p[1],"~")not in held and v.replace(p[1],"~")not in held
                    total+=u!=v
        assert total==1024
        print(i,pin(a),pin(b),pin(m),total)


if __name__=="__main__":check()
