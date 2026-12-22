"""BACKDROP. Count freely supplied alternatives. No recogniser in the actor."""
from pathlib import Path
import sys
import re
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import motif_run as source
from motif_run import old,signature,H,take,digest,PARENTS
from scriptorium_cases import prompts,carry
import autograph_course as course
import report

PANELS=source.m.TRAIN+source.m.HELD
ROLE=("place","ending","detail")
PLACE=frozenset(("stairs home village town water shelf door path market garden school park forest river "
        "house castle farm street road shop woods beach bridge room kitchen city hill tree field lake "
        "station library tower island church playground store").split())
FUNCTION=frozenset(("the a an to of as for he she her his them their it its in on and but had was were is are has "
        "you our with from just very who that this these those there which when now where once what how "
        "into out him all some did do my at not any one can could would should will two little other "
        "one day then only upon about more old down over under like back very after before").split())
WORD=re.compile("[a-z]+(?:'[a-z]+)*")
STOP=re.compile("[.!?]")


def lex(s):
    return tuple(WORD.findall(s.lower()))


def opening(book):
    t=book.get("opening",book["story"])["text"].strip()
    m=STOP.search(t)
    return t[:m.end()] if m else t


def words(text,name,job,item,cue):
    z=lex(text)
    exclude=set(lex(cue))|{w.lower() for w in (name,job,item)}
    bound=bool(STOP.search(text)) and 4<=len(z)<=32 and len(text)<=288
    ok=bound and bool(name) and z[0]==name.lower()
    unused=[x for x in z if x not in exclude]
    sites=set(unused)&PLACE
    chosen=next(iter(sites)) if ok and len(sites)==1 else ""
    last=z[-1] if ok and z[-1] in unused and 3<=len(z[-1])<=15 else ""
    others=[w for w in unused if w not in FUNCTION and 3<=len(w)<=15]
    detail=others[0] if ok and others else ""
    values=dict(place=chosen,ending=last,detail=detail)
    frame=int(any(z==lex(t.format(n=name,j=job,o=item)) for t in course.FIRST))
    info=dict(size=len(z),chars=len(text),boundary=int(bound),name=int(bool(name)),
               eligible=int(ok),sites=len(sites),frame=frame)
    # Only the examiner knows whether the original circumscribed viewport suffices.
    for k,v in values.items():
        info[k]=int(bool(v))
        info[k+"_index"]=z.index(v)+1 if v else 0
        info[k+"_first8"]=int(v in z[:8])
    return info,values


def examine(v,b,t):
    title=old.named(v,t,b) or ""
    first=opening(b)
    cue=prompts(v)[t["j"]]
    if carry(v):
        cue=t["request"]+" "+cue
    return words(first,title,t["job"],t["item"],cue)


def rows(root,a,i,v,codec):
    docs,scores,_=old.verify(root,v,take)
    old.checks(docs,codec,v)
    items=old.cases(v)
    out=[]
    for j,t in enumerate(items):
        assert t["j"]==j
        both=[examine(v,w[j],t) for w in docs]
        for d,(info,values) in enumerate(both):
            info.update(actor=a,seed=i,panel=v,draw=d,j=j,story=signature(docs[d][j]))
            assert info["name"]==scores[d*old.N+j]["valid"]
            for k,x in values.items():
                y=both[1-d][1][k]
                info[k+"_pair"]=int(bool(x and y and x!=y))
            out.append((info,values))
    assert len(out)==24
    return out


def total(block):
    allrows=[s for s,_ in block]
    out=dict(n=len(block),pairs=len(block)//2,receipts=signature(allrows))
    for k in ("name","boundary","eligible","frame"):
        out[k]=sum(r[k] for r in allrows)
    for k in ROLE:
        n=sum(r[k] for r in allrows)
        diff=sum(r[k+"_pair"] for r in allrows)
        assert diff%2==0 and diff<=n
        out[k]=n
        out[k+"_first8"]=sum(r[k+"_first8"] for r in allrows)
        out[k+"_unique"]=len({b[k] for _,b in block if b[k]})
        out[k+"_pairs"]=diff//2
        out[k+"_target"]=int(n>=12 and diff>=8 and len(block)==48)
    return out


def engine(a,i):
    path=source.origin(a,i)
    ref=source.spec(a,i)
    codec=old.Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    return path,ref,codec


def emit():
    data=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            if not (source.origin(a,i)/"restart.json").is_file():
                continue
            root,s,codec=engine(a,i)
            data["inputs"].append(dict(actor=a,seed=i,config=signature(s),
                    source=s["source"],author=s["body"],receipt=s["parent"],
                    rubric=signature([sorted(PLACE),sorted(FUNCTION),WORD.pattern,STOP.pattern]),
                    code=digest(Path(__file__))))
            panels={v:rows(root,a,i,v,codec) for v in PANELS}
            for block in panels.values():
                data["cases"].extend(r for r,_ in block)
            for group,which in [*((v,(v,)) for v in PANELS),("practice",source.m.TRAIN),
                                 ("held",source.m.HELD)]:
                data["summary"].append(dict(actor=a,seed=i,panel=group,
                                       **total(sum((panels[x] for x in which),[]))))
    for name,rs in data.items():
        report.output("backdrop_"+name+"_01.csv",rs)
    print("BACKDROP",len(data["inputs"]),len(data["cases"]))


if __name__=="__main__":
    emit()
