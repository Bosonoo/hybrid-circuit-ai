"""CHAPTERMARK. Examiner-only phrase selection. Never pass either target or location to a reader."""
from collections import defaultdict
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scriptorium_cases as world
from scriptorium_cases import N,PANEL,PARENTS,COURSES,signature

PIECES=1024
FIRST=32
LATE=300
# Normalise case on cues only. Require one intact lower-case target.
WORD=re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
SIZES=((1,4,10),(2,4,10),(3,4,10),(2,3,12))
EXCLUDE=set("""a the and or if it when then not its in to with who of that this they out about into while being been
as by from before after inside outside very would should does once much these could like upon only which next
where their them theirs just until having some such every suddenly someone more really ever might what whose
there were whom well down here those over under never back your will other either have than because came went
away little many through also around always each about other didn't said himself herself himself began across
myself right still couldn't shall since from must again first even looked told asked both together too now made
during without between yet all said most very more while whatever after instead ahead since left just once""".split())


def seal():
    return signature([world.lock(),PIECES,FIRST,LATE,WORD.pattern,SIZES,sorted(EXCLUDE)])


def words(s):
    return list(WORD.finditer(s))


def vocabulary(s):
    return {m.group().casefold() for m in words(s)}


def text(book):
    return "\n".join(book[k]["text"] for k in ("opening","story") if k in book)


def concordance(document,n):
    tokens=words(document)
    seen=defaultdict(list)
    for j in range(n,len(tokens)+1):
        span=tokens[j-n:j]
        key=tuple(t.group().casefold() for t in span)
        seen[key].append(j)
    return tokens,seen


def candidates(docs,exclude,size):
    n,lo,hi=size
    indices=[concordance(d,n) for d in docs]
    result=[]
    for key in indices[0][1].keys()&indices[1][1].keys():
        if any(not t.isascii() or not t.isalpha() for t in key):
            continue
        targets=[]
        spots=[]
        chars=[]
        for doc,(tokens,seen) in zip(docs,indices,strict=True):
            if len(seen[key])!=1:
                break
            pos=seen[key][0]
            if not FIRST<=pos<len(tokens):
                break
            t=tokens[pos]
            w=t.group()
            if not w.isalpha() or not w.islower() or not lo<=len(w)<=hi or w in exclude or w in key:
                break
            # No intervening punctuation and no answer straddling a contraction.
            seq=doc[tokens[pos-n].start():t.end()]
            if seq.casefold().split()!=[*key,w]:
                break
            if re.fullmatch(r"[A-Za-z]+(?:\s+[A-Za-z]+){%d}"%n,seq) is None:
                break
            targets.append(w)
            spots.append(pos)
            chars.append((tokens[pos-n].start(),t.start(),t.end()))
        if len(set(targets))==2:
            result.append(dict(cue=" ".join(key),positions=spots,targets=targets,characters=chars))
    return sorted(result,key=lambda x:(max(x["positions"]),sum(x["positions"]),x["cue"]))


def select(panel,j,books):
    item=world.cases(panel)[j]
    exclude=EXCLUDE|vocabulary(world.prompts(panel)[j])|vocabulary(item["request"])
    exclude.update((item["item"].casefold(),item["job"].casefold()))
    names=[world.named(panel,item,b) for b in books]
    docs=[text(b) for b in books]
    for x in names:
        exclude|=vocabulary(x)
    counts=[len(b["story"]["ids"]) for b in books]
    active=int(min(counts)>PIECES)
    unique=int(bool(names[0] and names[1] and names[0]!=names[1]))
    rows=[]
    for m,size in enumerate(SIZES):
        z=candidates(docs,exclude,size)
        winner=z[0] if z else None
        rows.append((dict(panel=panel,held=int(world.transfer(panel)),j=j,kind=m,span=size[0],
            min_letters=size[1],max_letters=size[2],pieces0=counts[0],pieces1=counts[1],long=active,
            words0=len(words(docs[0])),words1=len(words(docs[1])),distinct=unique,
            valid_names=int(all(names)),available=int(bool(z)),pairs=len(z),document=signature(docs),
            late=sum(min(x["positions"])>=LATE for x in z),late_pair=int(any(min(x["positions"])>=LATE for x in z)),
            answer0=winner["positions"][0] if z else -1,answer1=winner["positions"][1] if z else -1,
            late_selected=int(bool(z) and min(winner["positions"])>=LATE),
            length0=len(winner["targets"][0]) if z else 0,length1=len(winner["targets"][1]) if z else 0,
            cue_length=len(winner["cue"]) if z else 0,proof=signature([docs,winner]),choices=signature(z)),winner))
    return rows


def total(rows):
    out=[]
    keys={(x["panel"],x["j"],x["kind"]) for x in rows}
    assert len(keys)==len(rows)==4*N*len(SIZES)
    for held in (0,1):
        for m,size in enumerate(SIZES):
            subset=[v for v in rows if (v["kind"],v["held"])==(m,held)]
            assert len(subset)==2*N
            pool=[v for v in subset if v["available"]]
            out.append(dict(held=held,kind=m,n=len(subset),available=len(pool),
                    candidates=sum(v["pairs"] for v in subset),
                    long=sum(v["long"] for v in subset),both_long=sum(v["long"] for v in pool),
                    beyond=sum(v["late_pair"] for v in pool),
                    chosen_late=sum(v["late_selected"] for v in pool),
                    different_names=sum(v["distinct"] for v in pool),
                    same_names=sum(v["valid_names"]-v["distinct"] for v in pool),
                    lacking_names=sum(1-v["valid_names"] for v in pool),
                    first_threshold=int(m==1 and held and len(pool)>=8)))
    return out
