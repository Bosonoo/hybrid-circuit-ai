"""LOFT. Verify receipt chains and score free replies with the unchanged desk rules."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from tokenizers import Tokenizer
import report
from book_train import digest
from loft_run import config,folder,predecessors
from loft_cases import SETTINGS,CONDITIONS,CAPACITIES,deck,lock
from daybook_cases import TYPES,PATH,query,steps,grade_reply,caps
from daybook_evidence import verify
from spindle_cases import score,REPLIES
from spindle_train import ALPHABET


def identity(part):
    if part["missing"]:
        return (1,)
    return (0,part["text"],part["submitted"],part["draws"],part["blocked"])


def collect(row,q,d,active,total,tok,strings):
    if row["missing"]:
        assert not row["submitted"] and not row["correct"] and q not in strings
        return dict(missing=1,right=0)
    s=strings[q]
    assert sha256(s.encode("ascii")).hexdigest()==row["text"] and len(s)==row["ink"]
    prompt=query(d,"short",q)
    assert row["prompt"]==sha256(prompt.encode("ascii")).hexdigest()
    assert 1<=row["draws"]<=caps("short",q)[0] and row["submitted"]==row["clean"]==1-row["exhausted"]
    chain=predecessors()
    p=q
    n=0
    first=0
    while p:
        units=len(tok.encode(query(d,"short",p)).ids)
        if p=="draft":
            first=units
        n+=units
        p=chain[p]
    assert n==row["owner"] and row["stored"]==min(total,n)
    assert row["original"]==max(0,first-max(0,n-active))
    correct=grade_reply(d,"short",q,dict(text=s,reason="end" if row["submitted"] else "limit"))
    assert row["correct"]==correct
    return dict(missing=0,right=correct,**{k:row[k] for k in (
        "owner","original","stored","submitted","blocked","draws","ink","prompt","text")})


def visit(meta,d,cfg,summary,content,tok):
    assert set(summary)==set(steps("short"))
    label=dict(**meta,index=d["index"])
    answers={}
    items=[]
    for part,prev in predecessors().items():
        row=summary[part]
        assert row["missing"]==int(prev is not None and not summary[prev]["submitted"])
        item=collect(row,part,d,cfg["visible"],cfg["slots"],tok,content)
        answers[part]=dict(text=content.get(part,""),reason="end" if row["submitted"] else "limit")
        items.append(dict(**label,part=part,**item))
    totals=score(d,"short",answers)
    assert totals["needed"]==summary["draft"]["correct"]
    for part in REPLIES:
        assert totals["get_"+part]==summary[part]["correct"]
    correct={a["part"]:a["right"] for a in items}
    rec=dict(**label,**correct,**{k:totals[k] for k in ("nwords","needed","all_answers","switch","through")})
    rec["names"]=correct["change_name"]+correct["sham_name"]
    rec["survived"]=sum(summary[k].get("original",0) for k in ("change_name","sham_name"))
    rec["all_turns"]=int(all(correct.values()))
    rec["delivered"]=sum(v["submitted"] for v in summary.values())
    assert rec["through"]==int(all(correct[k] for k in PATH))
    return items,rec


GUARDS=("draft","item","job","switch",*TYPES)
SCORED=("through","names","all_answers","all_turns","survived","delivered",*steps("short"),"switch")


def panel(summary):
    assert len(summary)==12 and [r["index"] for r in summary]==list(range(12))
    return {k:sum(x[k] for x in summary) for k in SCORED}


def compare(native,masked,full,contrasts):
    """Reject even a single different reply in the cost-matched control."""
    a,b,c=map(panel,(native,masked,full))
    assert len(contrasts)==12
    changed=sum(e["differences"] for e in contrasts)
    delta={k:c[k]-b[k] for k in SCORED}
    retained=min(delta[k] for k in GUARDS)>=-1
    valid=not changed and a==b
    return dict(same=int(valid),different=changed,
                names=delta["names"],visits=delta["through"],
                rescued=sum(e["rescued"] for e in contrasts),lost=sum(e["lost"] for e in contrasts),
                **{k:delta[k] for k in GUARDS},retained=int(retained),
                passed=int(valid and retained and delta["names"]>=4 and delta["through"]>=2))


def emit():
    root=report.DATA
    tokenpath=root/"v2books/edition1/alphabet.json"
    if not tokenpath.is_file() or not (root/"v2loftcheck").is_dir():
        return
    assert digest(tokenpath)==ALPHABET
    tok=Tokenizer.from_file(str(tokenpath))
    tables=defaultdict(list)
    for i in (1,2,3):
        check=Path("v2loftcheck")/("queries"+str(i)+".json")
        if not (root/check).is_file():
            continue
        audit=report.read(check)
        assert audit["stamp"]["cases"]==lock() and not audit["hits"] and i==audit["stamp"]["seed"]
        tables["course"].append(dict(seed=i,source=audit["stamp"]["source"],cases=lock(),
                                      n=audit["total"],queries=audit["stamp"]["distinct"],hits=audit["hits"]))
        for split in SETTINGS:
            group={}
            content={}
            for arm,base in CONDITIONS.items():
                path=folder(Path("."),arm,i,split)
                if not (root/path/"settings.json").is_file():
                    continue
                cfg=report.read(path/"settings.json")
                assert all(cfg[k]==v for k,v in config(root,arm,i,split).items())
                key=report.FILES[(path/"settings.json").as_posix()]
                fit=Path("v2spindlefit"+base+str(i))
                last=report.read(fit/"progress.jsonl",True)[-1]
                assert last["kind"]=="finished" and last["sha256"]==cfg["model"]["sha256"]
                assert cfg["model"]["count"]==report.read(fit/"settings.json")["count"]
                meta=dict(seed=i,panel=split,variant=arm)
                tables["settings"].append(dict(**meta,arm=base,state=cfg["state"],slots=cfg["slots"],
                    active=cfg["visible"],weights=last["sha256"],parameters=cfg["model"]["count"],receipt=key,
                    temperature=cfg["temperature"],**cfg["program"]))
                content[arm]={}
                rows=[]
                for d in deck(split):
                    j=d["index"]
                    p=path/("q"+str(j).zfill(2)+".json")
                    if not (root/p).is_file():
                        continue
                    z=report.read(p)
                    assert z["index"]==j and z["config"]==key
                    raw=(root/p.with_suffix(".private")).read_bytes()
                    assert sha256(raw).hexdigest()==z["private"]
                    turns,rec=visit(meta,d,cfg,z["rows"],json.loads(raw),tok)
                    content[arm][j]=z["rows"]
                    for v in turns:
                        v["daybook"]=""
                    if split=="familiar" and arm not in ("masked","full"):
                        prior=root/("v2daybookafter"+base+str(i))
                        if (prior/("short"+str(j).zfill(2)+".json")).is_file():
                            assert report.read(Path(prior.name)/"settings.json")["model"]==cfg["model"]
                            traced,_,_=verify(prior,d,"short",reader=report.read)
                            for v in turns:
                                k=v["part"]
                                v["daybook"]=int(identity(traced[k])==identity(z["rows"][k]))
                    tables["turns"+str(i)].extend(turns)
                    rec.update(seconds=z["seconds"],receipt=z["private"])
                    rows.append(rec)
                    tables["visits"].append(rec)
                if len(rows)==12:
                    group[arm]=(cfg,rows)
                    tables["summary"].append(dict(**meta,**panel(rows)))
            if all(k in group for k in CAPACITIES):
                x,y,z=(group[k][0] for k in CAPACITIES)
                assert y["state"]==z["state"]==x["state"]+18432
                assert x["model"]==y["model"]==z["model"]
                diffs=[]
                for j in range(12):
                    a,b,c=(content[k][j] for k in CAPACITIES)
                    change=[k for k in steps("short") if identity(a[k])!=identity(b[k])]
                    rec=dict(seed=i,panel=split,index=j,differences=len(change),
                             first=next(iter(change),"same"),
                             rescued=sum(c[k]["correct"]>b[k]["correct"] for k in steps("short")),
                             lost=sum(c[k]["correct"]<b[k]["correct"] for k in steps("short")))
                    diffs.append(rec)
                tables["controls"].extend(diffs)
                decision=compare(*(group[k][1] for k in CAPACITIES),diffs)
                tables["decisions"].append(dict(seed=i,panel=split,**decision))
    for k,rows in tables.items():
        if rows:
            report.output("loft_"+k+".csv",rows)
    print("LOFT",len(tables["visits"]),"visits",len(tables["decisions"]),"complete contrasts")


if __name__=="__main__":
    emit()
