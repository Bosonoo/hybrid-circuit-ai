"""Factorial rewording of the first three turns in DAMASK. Synthetic text, no models."""
from pathlib import Path
import re,random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import damask_cases as d

FACTORS=("words","declaration","order","question","ending")
RE=re.compile("[A-Za-z]+")
FULL=31


def last(sentence,templates):
    hits=[x for x in templates if sentence.endswith(x)]
    assert len(hits)==1
    return sentence[:-len(hits[0])]


def unique(words,pool):
    x,=[v for v in words if v in pool]
    return x


def anchors(i):
    rng=random.Random(617397+163*i)
    seen=[]
    raw=d.exam(i,"novel")
    d.check(raw)
    for j in range(0,96,8):
        intro=last(raw[j][0][0],d.NEW["hush"])
        pieces=RE.findall(intro)
        exchange={}
        for p,t in zip(d.FRESH,d.q.VOCAB):
            source=sorted(set(p).intersection(pieces))
            assert len(source)==2
            exchange.update(zip(source,rng.sample(t,2)))
        for k in range(j,j+8,2):
            lines,words,_,thing,*_=raw[k]
            assert lines[:3]==raw[k+1][0][:3] and words[:3]==raw[k+1][1][:3]
            clauses=last(lines[0],d.NEW["hush"]).split(". ")
            assert len(clauses)==4 and clauses[-1].endswith(".")
            clauses[-1]=clauses[-1][:-1]
            sites=[unique(RE.findall(q),d.FRESH[0])for q in clauses]
            right=[unique(RE.findall(q),d.FRESH[2 if x<2 else 1])for x,q in enumerate(clauses)]
            assert len(set(sites))==2 and len(set(right))==4 and set(sites+right)==set(exchange)
            edges=list(zip(sites[:2],right[:2]))+list(zip(right[2:],sites[2:]))
            at=dict(edges)
            assert at[thing]==words[1]and at[at[thing]]==words[2]
            seen.append((tuple(lines[:3]),clauses,sites,right,edges,thing,exchange))
    assert len(seen)==48
    return seen


def deck(i,n,raw=None):
    assert i in (1,2,3)and 0<=n<=FULL
    data=anchors(i)if raw is None else raw
    rows=[]
    for lines,clauses,sites,right,edges,thing,exchange in data:
        def word(x):return x if n&1 else exchange[x]
        def convert(text):
            return text if n&1 else RE.sub(lambda m:exchange.get(m[0],m[0]),text)
        base=clauses if n&2 else [
            f"{a} went to the {b}"if j<2 else f"{a} has the {b}"
            for j,(a,b)in enumerate(zip(sites,right))]
        chain=base if n&4 else base[2:]+base[:2]
        hush=lines[0][len(last(lines[0],d.NEW["hush"])):] if n&16 else " Just read this."
        turns=[convert(". ".join(chain)+"."+hush)]
        for prompt,classic in zip(lines[1:],(f"Who has the {thing}?",f"Where is the {thing}?")):
            stem=last(prompt,d.NEW["end"])
            tail=prompt[len(stem):]if n&16 else " One word only."
            turns.append(convert((stem if n&8 else classic)+tail))
        if n==FULL:assert tuple(turns)==lines
        pairs=[(word(a),word(b))for a,b in edges]
        m=dict(pairs)
        x=word(thing)
        person=m[x]
        known=m[person]
        assert all(RE.findall(t).count(x)==1 for t in turns)
        rows.append((tuple(turns),pairs,x,person,known))
    for j,(lines,_,x,p,dest)in enumerate(rows):
        assert lines[1:]==rows[j^1][0][1:]==rows[j^2][0][1:]
        assert p==rows[j^1][3] and dest!=rows[j^1][4] and p!=rows[j^2][3]
        assert dest!=rows[j^2][4] and dest==rows[j^3][4]
    return rows


def generate(i):
    z=anchors(i)
    panels=[deck(i,m,z)for m in range(32)]
    assert len({d.q.old.digest(v)for v in panels})==32
    assert all(len({e[0]for e in data})==48 for data in panels)
    return panels


if __name__=="__main__":
    assert not sys.flags.optimize
    for i in (1,2,3):
        panels=generate(i)
        print(i,d.q.old.digest(panels),len({u[0]for panel in panels for u in panel}))
