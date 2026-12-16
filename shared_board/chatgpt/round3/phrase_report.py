"""R3PHRASE. Diagnostics of frozen R3FOLIOR records, with no new inference."""
from pathlib import Path
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from weave_exam import SALTS,Cases,TAGS,OUT,read,CODE as PREVIOUS
from folio_words import FRESH,language,held,text,SILENT
from folio_report import decode,write

CODE="R3PHRASE"
FAMILIES=("set","reject","ask")


def indices():
    # Recover a template only where its contact pattern is unambiguous.
    table={}
    for key in np.ndindex(8,8):
        if not held(key):
            continue
        for k,group in enumerate(FRESH):
            for i,fmt in enumerate(group):
                code,hit=language([text(fmt,key,"dax")],["dax"])
                v=(tuple(code[0]),tuple(hit[0]))
                if v in table:
                    assert table[v]==(k,i)
                table[v]=(k,i)
    return table


def buckets(w,lookup):
    code=w.tape.batch.code.numpy()
    match=w.tape.batch.hit.gt(0).long().numpy()
    ids=np.array([[lookup[tuple(a),tuple(b)] for a,b in zip(c,h,strict=True)]
                  for c,h in zip(code,match,strict=True)])
    k,i=ids.transpose(2,0,1)
    assert np.array_equal(k==0,w.tape.claim.numpy())
    assert np.array_equal(k==2,w.tape.asks.numpy())
    return k*8+i


def report():
    torch.set_num_threads(1)
    tags=indices()
    worlds={s:Cases(s,"deep") for s in SALTS}
    ids={s:buckets(w,tags) for s,w in worlds.items()}
    table=[]
    for tag in TAGS:
        report=read(OUT/PREVIOUS/(tag+"_test.json"))
        assert report["tag"]==tag
        for s,w in worlds.items():
            item=report["panels"][str(s)+"_deep"]
            for kind,fit in (("new",tag),("old",report["reference"])):
                d=item[kind]
                assert d["proof"]==w.stamp
                rate=np.asarray(d["write"])/10000.
                expected=w.labels().numpy()
                heard=decode(d["reply"]["ordinary"])
                for k,family in enumerate(FAMILIES):
                    for i,pattern in enumerate(FRESH[k]):
                        take=ids[s]==k*8+i
                        n=int(take.sum())
                        assert n>0
                        opened=rate[take]>.5
                        quiet=heard[take]==SILENT
                        correct=heard[take]==expected[take]
                        item_error=quiet if k==2 else opened!=(k==0)
                        table.append(dict(model=fit[:2],seed=int(fit[-1]),salt=s,
                            style=family+str(i+1),count=n,drive=100*rate[take].mean(),
                            high=100*opened.mean(),quiet=100*quiet.mean(),
                            error=100*item_error.mean(),response=100*correct.mean()))
    dest=OUT/CODE
    dest.mkdir(parents=True,exist_ok=True)
    write(dest/"per_panel.csv",table)
    print(len(table),"per-phrase records")


if __name__=="__main__":
    report()
