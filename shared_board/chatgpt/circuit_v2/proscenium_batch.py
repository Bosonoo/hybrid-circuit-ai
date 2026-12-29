"""Offline PROSCENIUM report check. Bind one source snapshot to a full group of visits.

The generator and separate execution replay continue to use proscenium_run.
The checks on every observation, response, carry, snapshot and package are identical.
Only the transitive source inventory is computed at both ends of an immutable batch,
instead of once per visit. Refuse results if it changed. See test_proscenium_batch.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from proscenium_run import folder,proof,cases,sealed,path,code,snapshot,pin,sha,compare


def validated(h,i,c,a):
    d=folder(h,i)
    src=proof(h,i)["cfg"]["parent"]if c=="opening"else proof(h,i)["sha"]
    reference=code()
    all_rows=[]
    identity0=set()
    for n,x in enumerate(cases.deck(i)):
        b,r=[sealed(path(d,c,a,n,p))for p in (False,True)]
        z=b["proof"]
        assert z==r["proof"]and z["code"]==reference and z["package"]==src
        assert (z["i"],z["course"],z["arm"],z["n"])==(i,c,a,n)
        u=z["value"]
        assert u["facts"]==pin(x)and u["snapshot"]==sha(snapshot(d,c,a,n))
        assert len(u["history"])==len(x["turns"])
        for q,(_,text)in zip(u["history"],x["turns"],strict=True):assert q["query"]==pin(text)
        assert all(y["reply"]["state"]==w["before"]for y,w in zip(u["history"],u["history"][1:]))
        identity0.add(z["actor"])
        compare(h,i,c,a,u,x)
        all_rows.append(dict(exam=round(1000*b["seconds"]),repeat=round(1000*r["seconds"]),
                      digest=b["digest"],output=u))
    assert len(identity0)==1
    assert code()==reference
    return all_rows,identity0.pop()
