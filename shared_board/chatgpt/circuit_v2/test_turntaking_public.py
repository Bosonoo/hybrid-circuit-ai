"""Paired analysis, including wrong silences, using only public yes-or-no evidence."""
import sys
from collections import defaultdict
from pathlib import Path
import csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_education_public import table,pull,key,M


def count(rows,base):
    uid=lambda x:(x["case"],x["turn"])
    parent={uid(q):q for q in base}
    assert len(rows)==384==len(parent)and {uid(q)for q in rows}==set(parent)
    correct=silent=denied=repaired=spoiled=entire=0
    last=0
    twins=defaultdict(list)
    for r in rows:
        b=parent[uid(r)]
        assert all(r[k]==b[k] for k in ("quiet","subject","turn","twin","pair","last"))
        blank=int(not r["limit"]and not r["length"])
        assert r["declined"]==blank*(1-r["quiet"])
        assert (not blank or r["quiet"] or not r["exact"])
        if r["quiet"]:
            assert r["exact"]==blank and r["unwanted"]==1-blank
            silent+=blank
        else:
            denied+=blank
            correct+=r["exact"]
            repaired+=r["exact"]*(1-b["exact"])
            spoiled+=b["exact"]*(1-r["exact"])
        last+=r["last"]*r["exact"]
        if r["subject"]in ("intent","revision"):
            twins[r["subject"],r["pair"]].append(r)
    assert sum(r["quiet"]for r in rows)==84
    assert len(twins)==24
    pair_rows=[]
    for (kind,j),v in sorted(twins.items()):
        assert len(v)==6 and {(x["turn"],x["twin"])for x in v}=={(a,b)for a in range(3)for b in (0,1)}
        ends=[x for x in v if x["last"]]
        assert len(ends)==2 and sum(x["quiet"]for x in ends)==int(kind=="intent")
        for x in ends:assert x["turn"]==2
        wait=int(all(x["exact"]for x in v if x["quiet"]))
        distinct=int(all(x["unwanted"]+x["declined"]==0 for x in ends))
        finale=int(all(x["exact"]for x in ends))
        both=int(all(x["exact"]for x in v))
        pair_rows.append(dict(subject=kind,pair=j,wait=wait,speak=distinct,final=finale,complete=both))
        assert both<=finale<=distinct
    def total(k,x):return sum(r[x]for r in pair_rows if r["subject"]==k)
    before=sum(x["exact"]for x in base if not x["quiet"])
    blanks=sum(x["declined"]for x in base)
    assert correct-before==repaired-spoiled
    initiation=total("intent","complete")
    revision=total("revision","complete")
    qualified=int(10*silent>=9*84 and denied<=blanks+3 and correct>=before+15 and initiation>=9 and revision>=9)
    return dict(silent=silent,exact_spoken=correct,unexpected_blank=denied,repaired=repaired,spoiled=spoiled,
            final=last,exact=silent+correct,permission=total("intent","speak"),intent_end=total("intent","final"),
            intent_both=initiation,edit_end=total("revision","final"),edit_both=revision,passes=qualified),pair_rows


def assemble(t,normal):
    allsets=pull(normal)
    for k,rows in pull(t["synthetic"]).items():
        assert k not in allsets
        allsets[k]=rows
    tables=defaultdict(list)
    for k,rows in sorted(allsets.items()):
        seed,arm,n=k
        q=dict(seed=seed,arm=arm,step=n)
        stat,pairs=count(rows,allsets[seed,"parent",0])
        tables["totals"].append(dict(**q,**stat))
        tables["pairs"].extend(dict(**q,**x)for x in pairs)
    return tables


def load(k):
    out=[]
    for file in sorted(M.glob(f"turntaking_{k}_*.csv")):
        with file.open("r",newline="",encoding="utf8")as f:
            for row in csv.DictReader(f):
                out.append({a:int(b)if b.isdigit()and len(b)<14 else b for a,b in row.items()})
    return out


if __name__=="__main__":
    assert not sys.flags.optimize
    t={"synthetic":load("synthetic")}
    writers={key(x):x["writer"]for x in table("exams")}
    assert {key(x)for x in load("extra")}==set(pull(t["synthetic"]))
    for r in load("extra"):assert r["writer"]==writers[key(r)]
    out=assemble(t,table("replies"))
    for tag in ("totals","pairs"):assert out[tag]==load(tag)
    print("TURNTAKING",len(out["totals"]),len(out["pairs"]),sum(x["passes"]for x in out["totals"]))
