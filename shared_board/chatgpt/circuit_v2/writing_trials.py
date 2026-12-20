"""Build a private offline comparison of the six verified DAYBOOK readers."""
import csv
import json
from hashlib import sha256
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
METRICS=HERE/"metrics"


def table(name):
    with (METRICS/("daybook_"+name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def find(rows,**spec):
    hit,=[r for r in rows if all(r[k]==str(v) for k,v in spec.items())]
    return hit


def payload(root):
    summary,visits,coverage=map(table,("summary","visits","shared"))
    out=[]
    for seed in (1,2,3):
        for arm in ("bare","once"):
            meta=dict(arm=arm+"balladlarge",seed=seed)
            link=("daybook_" if arm=="bare" else "daybook_memory_")+str(seed)+".html"
            file=root/link
            assert file.resolve().parent==root and not file.is_symlink()
            raw=file.read_bytes()
            page=find(summary,**meta,stage="desk")
            long=find(visits,**meta,stage="desk",mode="long",index=0)
            hits=find(coverage,**meta,stage="after",mode="long",index=0)
            assert page["clean"]==page["turns"]==page["restart"]=="144"
            assert long["clean"]==long["turns"]==long["restart"]=="9"
            assert page["different"]==long["different"]==page["unknown"]==long["unknown"]=="0"
            assert long["nwords"]==hits["count"] and hits["within"]=="0"
            assert int(long["passed"])==0
            data=dict(**meta,link=link,sha256=sha256(raw).hexdigest(),name=arm,
                      topics=int(page["passed_topic"]),short=int(page["passed"]),all=int(page["all_turns"]),
                      words=int(hits["count"]),overlap=int(hits["union8"]),run=int(hits["longest"]),
                      first=long["first"],turns=int(page["turns"])+int(long["turns"]),
                      ticks=int(page["used"])+int(long["used"]),drops=int(page["dropped"])+int(long["dropped"]))
            assert data["first"] in ("change_name:content","draft:content")
            assert data["drops"]==int(page["retries"])+int(long["retries"])
            assert b"__PAYLOAD__" not in raw
            out.append(data)
    return out


def build(root):
    base=(root/"private_readings").resolve()
    assert base.is_dir() and not base.is_relative_to(HERE)
    data=payload(base)
    tot=lambda k:sum(x[k] for x in data)
    assert [tot(k) for k in ("short","all","turns")]==[29,21,918]
    tpl=Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    assert tpl.count("__DATA__")==1
    raw=tpl.replace("__DATA__",json.dumps(data,sort_keys=True).replace("<","\\u003c")).encode("utf-8")
    p=base/"writing_trials.html"
    assert not p.is_symlink()
    if p.exists():
        assert p.read_bytes()==raw
    else:
        with p.open("xb") as f:
            f.write(raw)
    print(sha256(raw).hexdigest(),len(data),[(k,tot(k)) for k in ("turns","ticks","drops","words","overlap")])


if __name__=="__main__":
    build(Path(sys.argv[1]))
