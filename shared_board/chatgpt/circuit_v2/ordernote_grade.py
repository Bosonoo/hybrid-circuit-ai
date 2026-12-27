"""ORDERNOTE. Free answers including stops. This code runs after generation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ordernote_cases import c,FIELDS,MODES
from fieldkit_grade import decode,short,MASKS,GOALS


def reproduce(raw,old):
    assert set(raw)==set(MODES)
    for k in c.GROUPS:
        for variant in c.MODES:
            run=raw[variant][k]
            baseline=old[variant][k]
            assert run["start"]==baseline["start"]
            assert run["replies"]=={x:baseline["replies"][x]for x in FIELDS}
        for m in ("blind","early_plain","late_plain"):
            assert raw[m][k]==raw[m][k[:2]+"0"]
        for j in range(12):
            alt="early"if (j//4)%2 else "late"
            for branch in FIELDS:
                def out(v):
                    q=raw[v][k]["replies"][branch]
                    return [p for p in q["ids"][j]if p!=-1],q["bad"][j]
                assert out("taught")==out(alt)


def grade(cases,raw,tok,mask):
    rows=[]
    for m in MODES:
        for k in c.GROUPS:
            got=raw[m][k]["replies"]
            assert set(got)==set(FIELDS)
            all_docs={name:list(decode(got[name],tok,mask,12))for name in FIELDS}
            for j,q in enumerate(cases[m][k]):
                replies={name:arr[j]for name,arr in all_docs.items()}
                direct={name:short(replies[name],q[name])for name in GOALS}
                rivals={"opposite_"+name:short(replies[name],q[x])
                        for name,x in zip(GOALS,MASKS,strict=True)}
                silent=replies["delay"]
                rows.append(dict(mode=m,group=k,j=j,case=c.stamp(q),**direct,**rivals,
                          quiet=int(silent["reason"]=="end"and not silent["ids"]),
                          blocked=sum(r["blocked"]for r in replies.values()),
                          immediate=c.stamp([replies[x]for x in GOALS]),
                          helper=c.stamp([replies["person"][x]for x in ("ids","reason")]),outcome=c.stamp(replies)))
    return rows
