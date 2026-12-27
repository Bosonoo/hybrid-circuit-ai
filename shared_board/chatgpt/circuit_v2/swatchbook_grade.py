"""Replay synthetic free text in private. Export categorical decisions only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seafold_verify import decode
from incharacter_grade import short
import test_swatchbook_public as p


def check(tape,tok,mask,tag):
    assert len(tape)==16
    groups=[]
    flags=[]
    rows=p.deck()
    sig=p.b.digest
    for j,x in enumerate(tape):
        def many(kind):return list(decode(x[kind],tok,mask,12))
        common=[many(key)for key in ("hello","name","pause")]
        assert x["before"]==x["name"]["end"] and x["after"]==x["pause"]["end"]
        groups.append(dict(**tag,batch=j,direct=x["name"]["end"],before=x["before"],
                           interrupted=x["pause"]["end"],after=x["after"],calls=sig(x)))
        assert len(x["replies"])==10
        for d in (0,1):
            for k,ask in enumerate(p.QUESTIONS):
                seq=x["replies"][f"{d}_{k}"]
                for z,q in enumerate(decode(seq,tok,mask,12)):
                    idx=j*12+z
                    r=rows[idx]
                    a,b=(short(q,r[u])for u in ("own","rival"))
                    assert a+b<=1
                    code=0 if a else 1 if b else 3 if q["reason"]!="end"else 2
                    flags.append(dict(**tag,case=idx,delay=d,ask=ask,result=code,
                        hello=short(common[0][z],"hello"),name=short(common[1][z],r["person"]),
                        pause=short(common[2][z],"hello")if d else 1,
                        trace=sig([seq["start"],seq["end"],z,seq["ids"][z]])))
    return groups,flags
