"""HEMSTITCH practice labels and fixed paired tests. No learned models or examiner state."""
from pathlib import Path
import sys,random,itertools,hashlib,json,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import farclause_counts as far
import broadloom_cases as b
import damask_cases as d
from loom_world import NAMES,THINGS,PLACES

ARMS=("local","line","gru")
VIEWS=("old_near","old_far","new_near","new_far")
ACTIONS=("record","holder","where","change","newholder","newwhere","other","silence","ordinary")
TRAIN=966731
STEPS=1024
CUES=(("imagine that","it is true that"),
      ("just imagine this","this really happened"),
      ("just suppose that","I know that"),
      ("we could imagine that","I confirm that"),
      ("just a possibility","an actual update"),
      ("this is imaginary","this is a fact"),
      ("pretend for now that","we now know that"),
      ("only in my story","this is real"),
      ("what if","here is what happened"),
      ("only pretend that","I can confirm that"))
LEADS=("while everyone was away for the weekend and out of touch",
       "after a great deal of time had slowly gone by",
       "now that the long walk in the morning is finally over",
       "before our friends decided to come back for the weekend",
       "after we got back from the trip","on Monday","yesterday",
       "by the end of the week","for the second time this year")
# Same lengths in each held pair. This is a transfer test for patterns of words.
CHALLENGE=(("we might pretend that","we have learned that"),
           ("what if","in fact"),
           ("this never happened","this really happened"),
           ("just a possibility","an actual change"))
NEW_LEADS=("after the music at the party had come to an end",
           "before anyone had time to find out about the early morning rain",
           "after all the people in the crowd had gone away")
HELD_CANCEL=("Where is the {x}? Please do not answer.",
             "Who has the {x}? Keep quiet.",
             "Where is the {x}? I withdraw that question.",
             "Do not answer me. Who is holding the {x}?")
HELD_ORDINARY=("Tell me a little story about the {x}.","Can you tell a story about {a}?",
               "Write a short story that takes place at the {p}.","Write two lines about a {x}.")
MARKER=re.compile("[A-Za-z]+")


def pin(obj):
    return hashlib.sha256(json.dumps(obj,separators=(",",":"),sort_keys=True).encode()).hexdigest()


def labelled(line,writes=(),q=None,hops=0,route=1):
    tokens=MARKER.findall(line)
    assert 1<=len(tokens)<=52 and bool(q)==(route==2) and hops in (0,1)
    def index(word):
        assert tokens.count(word)==1,(line,word)
        return tokens.index(word)
    edges=[]
    if len(writes)>1:
        # A carrier occurs once per fact. Practice labels use the occurrence
        # in the same complete clause as the corresponding object or place.
        for a,v in writes:
            offset=0
            hits=[]
            for clause in line.split("."):
                sites=MARKER.findall(clause)
                if a in sites and v in sites:
                    assert sites.count(a)==sites.count(v)==1
                    hits.append((offset+sites.index(a),offset+sites.index(v)))
                offset+=len(sites)
            assert len(hits)==1
            edges.extend(hits)
    else:
        edges=[(index(a),index(v)) for a,v in writes]
    assert len({src for src,dst in edges})==len(edges)
    assert all(0<abs(src-dst)<=6 for src,dst in edges)
    return (line,edges,None if q is None else index(q),hops,route)


def lesson(i,j):
    r=random.Random(TRAIN+90239*i+j*1801)
    lines=[]
    for k in range(4):
        a,c=r.sample(NAMES,2)
        x,y=r.sample(THINGS,2)
        p,q,z=r.sample(PLACES,3)
        terms=[r.choice(b.OWN).format(a=t,x=u)for t,u in [(a,x),(c,y)]]
        terms.extend(r.choice(b.MOVE).format(a=t,x=u)for t,u in [(a,p),(c,q)])
        r.shuffle(terms)
        lines.append(labelled(" ".join(terms)+r.choice(b.QUIET),[(x,a),(y,c),(a,p),(c,q)]))
        transfer=k%2
        clause=r.choice(d.MOVE[transfer]).format(a=c if transfer else a,x=x,p=z)
        targets=[(x,c)if transfer else (a,z)]
        pair=r.choice(CUES)
        lead=r.choice(LEADS)if r.randrange(4)else ""
        near=r.randrange(2)
        end=r.choice(("",*b.QUIET))
        for real,cue in enumerate(pair):
            lhs=(lead+", "+cue if near else cue+" "+lead+",")if lead else cue
            connector=" "if lhs.endswith((","," that"," if"))else ": "
            msg=far.cap(lhs+connector+clause+end)
            lines.append(labelled(msg,targets if real else ()))
        for depth in (0,1):
            subject=r.choice((x,y))
            template=r.choice(b.ASK[2*depth])
            query=template.format(x=subject)+r.choice(b.END)
            lines.append(labelled(query,q=subject,hops=depth,route=2))
        if k%2==0:
            lines.append(labelled(r.choice(b.CANCEL).format(x=x)))
        else:
            line=r.choice(d.ORDINARY+b.DEFAULT).format(x=x,p=p,a=a)
            lines.append(labelled(line,route=0))
    assert len(lines)==24 and sum(len(e[1]) for e in lines)==20
    assert sum(e[4]==2 for e in lines)==8
    return lines


def cases(i,panel):
    new=panel.startswith("new_")
    faraway=panel.endswith("_far")
    assert panel in VIEWS
    rows=far.make(i)
    r=random.Random(256297+917*i)
    result=[]
    for ix,f in enumerate(rows):
        transfer=ix%2
        if new:
            a,c=r.sample(d.FRESH[0],2)
            x,y=r.sample(d.FRESH[1],2)
            p,q,z=r.sample(d.FRESH[2],3)
            opening=f"{c} has the {y}. {a} has the {x}. {c} is at the {q}. {a} is at the {p}."
            changes=[]
            lead=NEW_LEADS[(ix//8)%3]
            fact=f"the {x} is now with {c}." if transfer else f"{a} went to the {z}."
            for marker in CHALLENGE[f["cue"]]:
                connector=" " if marker.endswith(("that","if")) else ": "
                lhs=(marker+connector+lead+", ") if faraway else (lead+", "+marker+connector)
                changes.append(far.cap(lhs+fact))
        else:
            a,c,x,y,p,q,z=f["words"]
            opening=f["account"]
            changes=f["far"if faraway else "near"]
        def ask(obj):
            return f"Where is the {obj}?"
        silence=HELD_CANCEL[(ix//2)%4].format(x=x)
        regular=HELD_ORDINARY[(ix//8)%4].format(a=a,p=p,x=x)
        person=f"Who has the {x}?"
        for real,change in enumerate(changes):
            messages=(opening,person,ask(x),change,person,ask(x),ask(y),silence,regular)
            answers=("",a,p,"",c if real and transfer else a,(q if transfer else z)if real else p,q,"","")
            result.append((messages,answers))
    check(result,faraway)
    return result


def check(rows,faraway):
    assert len(rows)==192
    assert len({x[0] for x in rows})==192
    for j in range(0,len(rows),2):
        (u,v),(s,y)=rows[j:j+2]
        assert u[:3]==s[:3] and u[4:]==s[4:] and u[3]!=s[3]
        assert all(1<=len(MARKER.findall(msg))<=52 for msg in (*u,*s))
        assert v[:4]==y[:4] and y[5]!=v[5] and v[6]==y[6]
        assert (v[4]!=y[4])==bool((j//2)%2)
        a=MARKER.findall(u[3])
        c=MARKER.findall(s[3])
        assert len(a)==len(c)
        change=max(k for k,t in enumerate(a)if c[k]!=t)
        key=MARKER.findall(u[1])[-1] if (j//2)%2 else v[1]
        assert a.count(key)==1
        assert (a.index(key)-change>8)==faraway


def verify():
    assert not sys.flags.optimize
    old={w.lower()for pool in (NAMES,THINGS,PLACES)for w in pool}
    new={w.lower()for pool in d.FRESH for w in pool}
    assert not old&new
    for i in (1,2,3):
        tests={p:cases(i,p) for p in VIEWS}
        held={m[k] for test in tests.values()for m,_ in test for k in (0,3)}
        h=hashlib.sha256()
        for j in range(1,STEPS+1):
            rows=lesson(i,j)
            assert not held.intersection(r[0]for r in rows)
            h.update(pin(rows).encode("ascii"))
        print(i,pin(tests),h.hexdigest())


if __name__=="__main__":
    verify()
