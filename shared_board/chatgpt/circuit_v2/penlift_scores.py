"""PENLIFT. Is an apparent recovered word breaking another word? Recount existing outputs only."""
from pathlib import Path
from hashlib import sha256
import sys
import json
import re
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midstream_cases as m
from autograph_course import NAMES,ALPHABET
from autograph_cases import PARENTS
from tokenizers import Tokenizer

LOOK=("sidelightread","sidelightrreadlexical","sidelightrreadscramble")
TERMS=set(NAMES)


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def take(f):
    return json.loads(f.read_bytes())


def parts(tok,r):
    seq=[tok.decode([v-8]) for v in r["ids"]]
    assert "".join(seq)==r["text"]
    return seq


def placements(s,pieces,own,donor,carry):
    assert "".join(pieces)==s
    found=m.first(s)
    defined=bool(own and (carry or found))
    pair=int(defined and bool(donor) and own.casefold()!=donor.casefold())
    cut=0 if carry else len(found)
    previous=0
    out=Counter()
    for j,w in enumerate(pieces):
        pos=previous
        previous+=len(w)
        if j<1 or not re.match(r" [A-Z]",w):
            continue
        word=re.match(r" ([A-Z][a-z]*)\b",s[pos:])
        known=bool(word and word[1] in TERMS)
        after=defined and pos>=cut
        alt=bool(word and word[1].casefold()!=own.casefold())
        for k,ok in (("caps",True),("list",known)):
            if ok:
                out[k]+=1
                out[k+"_set"]+=int(after)
                out[k+"_late"]+=int(after and j>=m.STEP)
                out[k+"_other"]+=int(after and j>=m.STEP and alt)
                out[k+"_pair"]+=int(pair and j>=m.STEP and after and alt)
    data={w:out[w] for x in ("caps","list") for w in (x,x+"_set",x+"_late",x+"_other",x+"_pair")}
    return dict(defined=int(defined),different=pair,**data)


def collision(before,denied,active):
    # The actual unassisted proposal would have appended to an existing word.
    letter=lambda c:bool(re.match("[A-Za-z]",c))
    continuing=int(letter(before[-1:]) and letter(denied[:1]))
    space=int(active.startswith(" "))
    return dict(continuation=continuing,joined=int(letter(active[:1])),
        split=continuing*int(not letter(active[:1])),spaced=space,
        newword=int(denied.startswith(" ")),upper=int(bool(re.match(" [A-Z]",denied))),
        stop=int(not denied))


def established(known,s,k,carry):
    return known if (carry or (m.first(s) and k>=len(m.first(s)))) else ""


def returns(text,ended,word):
    if not word:
        return False
    return bool(re.search(" "+re.escape(word)+(r"(?=[^A-Za-z]|$)" if ended else r"(?=[^A-Za-z])"),text))


def attempts(p,key,original,known,meta,take=take):
    f=p/(key+".json")
    if not f.exists():
        return [],[]
    stamp=take(f)
    assert stamp["settings"]==digest(p/"settings.json")
    raw=f.with_suffix(".private")
    assert digest(raw)==stamp["work"]
    rec=take(raw)
    n=0
    rows=[]
    check=p/(key+"_restart.json")
    if check.is_file():
        assert take(check)["source"]==digest(f)
    for d,run in enumerate(rec["active"]):
        for j,t in enumerate(run["taps"]):
            n+=1
            book=rec["control"][d][j]
            assert {a:b for a,b in book.items() if a!="pieces"}==original[d][j]
            if t is None:
                continue
            k=t["step"]
            prefix="".join(book["pieces"][:k])
            current=run["books"][j]
            assert current["pieces"][:k]==book["pieces"][:k]
            assert len(book["pieces"])>=k
            q={a:series[j] for a,series in run["probe"].items()}
            assert q["denied"]==q["blank"]
            for label,example in (("denied",book),("own",current)):
                assert q[label]["text"]=="".join(example["pieces"][k:k+m.NEXT])
            ours=established(known[d][j],book["story"]["text"],len(prefix),key=="carry")
            hit=lambda tag:returns(q[tag]["text"],q[tag]["end"],ours)
            gain=int(hit("own") and not hit("denied"))
            counts=collision(prefix,q["denied"]["text"],q["own"]["text"])
            rows.append(dict(**meta,draw=d,j=j,step=k,valid=int(bool(ours)),
                gain=gain,damaged=gain*counts["split"],late=int(k>=m.STEP),
                correct_word_only=int(q["own"]["text"].startswith(" "+ours) and hit("own")) if ours else 0,
                **counts,threshold=take(p/"settings.json")["threshold"],strength=t["pressure"],
                record=m.signature(q)))
    assert n==2*m.N and len(rows)==stamp["score"]["look"]
    assert sum(r["gain"] for r in rows)==stamp["score"]["repair"]
    note=dict(**meta,starts=n,taps=len(rows),verified=int(check.is_file()),source=digest(f),
              receipt=digest(check) if check.is_file() else "pending")
    for x in ("continuation","split","spaced","newword","upper","stop","gain","damaged","late"):
        note[x]=sum(v[x] for v in rows)
    return rows,[note]


def census(h,take=take):
    path=h/"v2books/edition1/alphabet.json"
    assert digest(path)==ALPHABET
    tok=Tokenizer.from_file(str(path))
    samples=[]
    cases=[]
    panels=[]
    reports=[]
    held=m.rows("begin")
    for i in (1,2,3):
        for a in PARENTS:
            group=a+str(i)
            p=h/("v2midstream"+group)
            for key in m.PANELS:
                f=p/(key+".json")
                receipt=p/(key+"_restart.json")
                if not receipt.exists():
                    continue
                assert take(receipt)["source"]==digest(f)
                stamp=take(f)
                assert digest(f.with_suffix(".private"))==stamp["proof"]
                books=take(f.with_suffix(".private"))
                result,s=m.audit(key,books)
                assert s==stamp["score"] and m.signature(result)==stamp["items"]
                names=[[m.identity(key,t,u) for t,u in zip(held,c,strict=True)] for c in books]
                ident=dict(actor=a,seed=i,panel=key)
                items=[]
                for d,series in enumerate(books):
                    for j,book in enumerate(series):
                        story=book["story"]
                        pos=placements(story["text"],parts(tok,story),names[d][j],names[1-d][j],key=="carry")
                        items.append(dict(**ident,draw=d,j=j,**pos,pieces=len(story["ids"]),proof=m.signature(book)))
                samples.extend(items)
                summary=dict(**ident,starts=len(items),source=digest(f),proof=digest(receipt))
                for x in ("defined","different","caps","caps_set","caps_late","caps_pair","list","list_late","list_pair"):
                    summary[x]=sum(q[x]>0 for q in items)
                panels.append(summary)
                for mode in LOOK:
                    turns,batch=attempts(h/("v2"+mode+group),key,books,names,dict(**ident,arm=mode),take)
                    reports.extend(batch)
                    cases.extend(turns)
    return dict(subjects=samples,opportunities=panels,attempts=cases,results=reports)


def emit():
    import report
    h=report.DATA
    data=census(h,lambda p:report.read(p.relative_to(h)) if p.suffix==".json" else take(p))
    for k,v in data.items():
        if v:
            report.output("penlift_"+k+".csv",v)
    print("PENLIFT",*[len(v) for v in data.values()])


if __name__=="__main__":
    emit()
