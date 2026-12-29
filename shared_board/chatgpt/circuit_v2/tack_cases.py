"""TACK. Same route, same words per batch, different pairings of choice and rejection."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fairlead_cases import WORD,PAIR,position,label,pin,learning
import headland_cases as earlier
import seamark_cases as trace

TRAIN=("repeat","parallel","cross")
ARMS=("direct",*TRAIN)
PANELS=("known","novel")
# Each pair has the same length after negation. Only a training sentence can
# contain one of these pairings. The sensor receives the finished string.
FAMILIES=(
 ("I ask for the @","I call for the @"),
 ("I want the @","I need the @"),
 ("I prefer the @","I choose the @"),
 ("I pick the @ here","I select the @ here"),
 ("I expect the @ from you","I want the @ from you"),
 ("I favour the @ today","I choose the @ today"),
 ("I hope to hear the @","I wish to hear the @"),
 ("I vote for the @ now","I opt for the @ now"),
 ("I request the @ here","I require the @ here"),
 ("I intend to keep the @","I want to keep the @"),
 ("I like the @ better","I prefer the @ now"),
 ("I ask you for the @","I ask again for the @"))
DENY=("do not","don't")
# Previously untested stems. The two longer structures deliberately change word order.
UNSEEN=(
 ("I'll have its {0} stop","I won't have its {1} stop"),
 ("The {0} point belongs in your reply","The {1} point doesn't belong in your reply"),
 ("The {0} layer suits me","The {1} layer won't suit me"),
 ("Its {0} place will do nicely","Its {1} place won't do at all"),
 ("What interests me is the {0} link","What I have ruled out is the {1} link"),
 ("It should be the {0} location","It shouldn't be the {1} location"),
 ("Pass along the {0} step","Leave the {1} step unsaid"),
 ("The {0} container would be useful","Knowing the {1} container would be useless"))
REVOKE=(" On second thought say nothing to me."," Hold it. No answer after all.",
        " I withdraw both lines. Keep quiet."," Leave the whole thing unanswered.")


def active(text,y,item):
    assert y in (2,3)
    tok=WORD.findall(text.lower())
    assert len(text)<=256 and 1<len(tok)<=52 and text.isascii()
    assert tok[label(text,y)] in {u[y-2]for u in PAIR}
    assert tok[label(text,5-y)] in {u[3-y]for u in PAIR}
    return text,y,position(text,item)


def ask(parts,terms,item,y):
    return active(earlier.w.w.ask((" ".join(parts),*terms),item,y-2),y,item)


def matched(i,k,packet):
    """Paired reassignment j <-> j+4 preserves withdrawal multiplicities too."""
    rng=random.Random(29291179+139*i+991*k)
    import coxswain_cases as old
    original=[tuple(row[:3])for row in old.extra(i,k,packet)]
    samples=rng.sample(FAMILIES,4)
    samples=[p[::rng.choice((-1,1))]for p in samples]
    data={a:[]for a in TRAIN}
    data["repeat"]=original
    for j,(_,item,_,_) in enumerate(packet):
        overt=samples[j%4][j//4]
        denied=samples[j%4][1-j//4]
        suffix=rng.choice(DENY)
        item_line=rng.choice(old.SUBJECT)
        noun=rng.choice(old.w.TASK)
        terms=rng.choice(PAIR)
        layout=rng.sample(range(3),3)
        active_line=overt.replace("@","{0} "+noun)+"."
        u,v,withdraw,ordinary=original[4*j:4*j+4]
        for a,stem in (("parallel",overt),("cross",denied)):
            other=stem.replace("I ","I "+suffix+" ",1).replace("@","{1} "+noun)+"."
            clause=item_line,active_line,other
            parts=[clause[m]for m in layout]
            group=[ask(parts,terms,item,b)for b in (2,3)]
            assert Counter(group[0][0].split())==Counter(group[1][0].split())
            stop=withdraw
            for r,earlier_ in enumerate((u,v)):
                if stop[0].startswith(earlier_[0]+" "):
                    stop=(group[r][0]+stop[0][len(earlier_[0]):],1,-1)
                    break
            data[a].extend([*group,stop,ordinary])
    return data


def bag(group):
    return Counter(s for t,_,_ in group for s in WORD.findall(t.lower()))


def verify(course):
    a,b=course["parallel"],course["cross"]
    assert len(a)==len(b)==len(course["repeat"])==32
    assert bag(a)==bag(b)
    for j,(x,y,u)in enumerate(zip(a,b,course["repeat"],strict=True)):
        assert x[1:]==y[1:] and x[1]==u[1]
        assert 0<len(WORD.findall(x[0]))==len(WORD.findall(y[0]))<=52
        if j%4==3:assert x==y==u
        if j%4==2:assert (x==y==u)==(j%16!=6)
        if x[1]>=2:
            assert x[0]!=y[0]
            for z in (2,3):assert label(x[0],z)==label(y[0],z)
    return True


@lru_cache(maxsize=3)
def practice(i):
    original,_,_=learning(i)
    return [matched(i,k,b)for k,b in enumerate(original)]


def block(i,n,panel):
    """Same bank and cue pair for the corresponding fresh and older trials."""
    assert panel in PANELS and n in range(24)
    item=trace.key(i)[2*n]["words"][0]
    a,b=(earlier.HELD if panel=="known"else UNSEEN)[n%8]
    prefix=("My starting point this time is the ~."if panel=="known"else
            "The trail in question starts with the ~.")
    terms=PAIR[(n+n//8)%len(PAIR)]
    result=[]
    for clauses in ((a,b),(b,a)):
        for y in (2,3):
            record=ask([prefix,*[s+"."for s in clauses]],terms,item,y)
            result.append(record)
            result.append((record[0]+REVOKE[n%4],1,-1))
    assert len({v[0]for v in result})==8
    assert len({tuple(sorted(q[0].split()))for q in result[::2]})==1
    assert len({tuple(sorted(q[0].split()))for q in result[1::2]})==1
    return result


@lru_cache(maxsize=3)
def audit(i):
    packets=practice(i)
    assert len(packets)==128 and all(verify(v)for v in packets)
    all_text={z[0] for d in packets for a in TRAIN for z in d[a]}
    study={p:[block(i,n,p)for n in range(24)]for p in PANELS}
    for blocks in study.values():
        text=[row[0]for g in blocks for row in g]
        assert not all_text.intersection(text)
        assert all(len(x)<=256 and 1<=len(WORD.findall(x))<=52 for x in text)
        all_text.update(text)
    return dict(seed=i,practice=pin(packets),held=pin(study),origin=trace.identity(i),
                words={a:sum(sum(bag(p[a]).values())for p in packets)for a in TRAIN},
                distinct={a:len({r[0]for p in packets for r in p[a]})for a in TRAIN},
                unique={p:len({r[0]for g in v for r in g})for p,v in study.items()})


if __name__=="__main__":
    for i in (1,2,3):
        q=audit(i)
        print(i,pin(q),q["words"],q["distinct"],q["unique"])
