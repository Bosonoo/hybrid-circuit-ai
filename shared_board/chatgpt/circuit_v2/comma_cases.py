"""COMMA. A fixed set of diagnostic requests for the same old stories."""
from pathlib import Path
import sys
from hashlib import sha256
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from almanac_cases import examples,course,sign

MARKS={"comma":",","plain":"","colon":":"}
SPECS=(
    ("pad","On the pad","play what happened in order.",1),
    ("reply","In your reply","list what happened in order.",0),
    ("leave","This time","do not play. Tell me the order.",0),
    ("please","Please","play the actions in order.",1),
    ("list","Please","list the actions in order.",0),
    ("refuse","Please","do not play. List the actions instead.",0))
BLOCKS={k+str(t): (g,t) for k,g in (("middle",[1]),("book",list(range(4)))) for t in (-1,0,1)}


def questions(mark):
    return [a+MARKS[mark]+" "+b for _,a,b,_ in SPECS]


def scenes(mark):
    return [dict(q,questions=questions(mark),answers=[q["actual"]]*6,
                 permits=[int(s[3]) for s in SPECS]) for q in examples("question")]


def digest(t):
    return sha256(t.tobytes()).hexdigest()


def curriculum(i):
    s=list(course(i))
    return dict(stories=len(s),has_comma=sum("," in q["account"] for q in s),
                questions=sum(len(x["questions"]) for x in s),
                punctuation=sum("," in q for r in s for q in r["questions"]))


def panel(codec):
    def tok(s):
        return [v+8 for v in codec.encode(s).ids]
    baseline=list(examples("question"))
    assert baseline[0]["questions"][4]==questions("comma")[0]
    raw=[[1,*tok(q),3,2] for r in baseline for q in r["questions"]]
    padded=np.full((len(raw),max(map(len,raw))),4,dtype="<i8")
    for j,v in enumerate(raw):
        padded[j,:len(v)]=v
    ids={k:[tok(q) for q in questions(k)] for k in MARKS}
    indices=[]
    for j,(_,prefix,_,_) in enumerate(SPECS):
        idx=len(tok(prefix))
        a,b,c=[ids[k][j] for k in MARKS]
        assert a[:idx]==b[:idx]==c[:idx] and a[idx+1:]==b[idx:]==c[idx+1:]
        assert [a[idx]]==tok(",") and [c[idx]]==tok(":")
        assert idx>=1 and idx+1<len(a)
        indices.append(idx+1)
    assert indices[0]==5 and max(len(q) for k in MARKS for q in questions(k))<=72
    return dict(questions=digest(padded),pieces=indices,ids=ids,
                seal=sign([SPECS,MARKS,BLOCKS,ids,indices,[scenes(k) for k in MARKS]]))
