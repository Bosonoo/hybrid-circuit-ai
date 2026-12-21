"""Retrospective matched counts on public FOOTHOLD, FERRY and FERRYR scores.

No data root, model, access token or additional supervision. Run with
Python 3.10 or later. The input tables live beside the other public scores.
"""
from collections import defaultdict
import csv
from hashlib import sha256
import io
from pathlib import Path


ROOT=Path(__file__).resolve().parent/"metrics"
FAMILIES=("briefbase","balladlarge","equalres")
SEEDS=("1","2","3")
VIEWS=("normal","rotate")


def inputs(prefix,links,shards=False):
    files=sorted(ROOT.glob(prefix+"_[0-9][0-9].csv")) if shards else [ROOT/(prefix+".csv")]
    assert files
    rows=[]
    for j,s in enumerate(files,1):
        if shards:
            assert s.name==prefix+"_%02d.csv"%j
        data=s.read_bytes().replace(b"\r\n",b"\n")
        lines=list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        links.append(dict(table=prefix,part=j,n=len(lines),digest=sha256(data).hexdigest()))
        rows.extend(lines)
    return rows


def save(name,rows):
    assert rows and all(set(t)==set(rows[0]) for t in rows)
    out=io.StringIO()
    stream=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    stream.writeheader()
    stream.writerows(rows)
    path=ROOT/("paired_"+name+".csv")
    if not path.is_file() or path.read_text("utf-8")!=out.getvalue():
        path.write_text(out.getvalue(),"utf-8",newline="\n")


def recovery(a,b):
    base={(q["family"],q["seed"],q["stage"]):q for q in a}
    cross={(q["family"],q["seed"],q["stage"],q["query"]):q for q in b}
    assert len(base)==len(a)==45 and len(cross)==len(b)==135
    for (family,i,stage),x in sorted(base.items()):
        transfer=cross[family,i,stage,"plain"]
        self_row=cross[family,i,stage,transfer["original"]]
        assert int(transfer["n"])==int(x["n"])==288
        assert int(transfer["base"])==int(self_row["names"])==int(x["native"])
        assert self_row["complete"]==x["complete"]
        hits=int(transfer["names"])
        repaired=int(transfer["repaired"])
        spoiled=int(transfer["spoiled"])
        assert hits==int(x["native"])+repaired-spoiled
        assert hits<=int(x["reachable"])+int(x["border"])
        yield dict(seed=i,family=family,stage=stage,control=transfer["original"],n=288,
              possible=x["reachable"],border=x["border"],native=x["native"],familiar_query=hits,
              repaired=repaired,spoiled=spoiled,groups=48,original=x["complete"],
              revised=transfer["complete"])


def address(r):
    return r["family"],r["seed"],r["panel"],r["j"],r["view"]


def join(a,b):
    prior={address(r):r for r in a}
    revision={address(r):r for r in b}
    assert len(a)==len(prior)==8604 and len(b)==len(revision)
    assert set(revision)<=set(prior)
    for key,x in revision.items():
        y=prior[key]
        for k in ("task","proposal","intended","read","spelled","choice"):
            assert x[k]==y[k],(key,k)
        assert x["old"]==y["proper"] and x["old_code"]==y["code"]
        assert int(x["unsafe"])==max(int(x[k]) for k in ("new_wrong","new_raw","new_stuck"))
        assert int(x["new"])-int(x["old"])==int(x["gained"])-int(x["lost"])
    return prior,revision


def same_choices(prior):
    candidates=defaultdict(dict)
    for key,x in prior.items():
        if x["task"]!="4" or x["view"] not in VIEWS:
            continue
        f,i,tag,n,view=key
        candidates[(i,tag,n)][f,view]=x
    n=sum(len(d) for d in candidates.values())
    assert n==len(candidates)*6
    shared={k for k,d in candidates.items() if all(y["proposal"]=="1" for y in d.values())}
    return candidates,shared


def count_pairs(prior,revision):
    pairs,shared=same_choices(prior)
    for (i,panel,j),g in sorted(pairs.items()):
        for family in FAMILIES:
            before=[g[family,v] for v in VIEWS]
            after=[revision.get(address(x)) for x in before]
            assert len({x["topic"] for x in before})==1
            matched=int((i,panel,j) in shared)
            eligible=int(all(x["proposal"]=="1" for x in before))
            assert eligible>=matched
            ok=int(all(x["proper"]=="1" for x in before))
            available=int(all(after))
            assert available or not any(after)
            new=int(all(x["new"]=="1" for x in after)) if available else -1
            assert ok<=eligible and new<=eligible
            yield dict(seed=i,family=family,panel=panel,trial=j,topic=before[0]["topic"],
               common=matched,eligible=eligible,both=ok,available=available,revised=new,
               first=before[0]["code"],second=before[1]["code"],
               first_after=after[0]["new_code"] if available else -1,
               second_after=after[1]["new_code"] if available else -1,
               repaired=int(new>ok) if available else -1,lost=int(new<ok) if available else -1)


def tally(prior,revision,pairs):
    for i in SEEDS:
        for family in FAMILIES:
            def take(p):
                return [r for r in p if r["seed"]==i and r["family"]==family]
            subset=take(pairs)
            values=[r for r in subset if r["common"]]
            selected=[(family,i,r["panel"],r["trial"],view) for r in values for view in VIEWS]
            failed=[u for u in selected if prior[u]["proper"]=="0"]
            a=[u for u in failed if prior[u]["code"]=="8"]
            rows=take(revision.values())
            available=bool(rows)
            assert len(rows)==956*int(available)
            assert all(x["available"]==available for x in subset)
            def count(field):
                return sum(x[field] for x in values) if available else -1
            def total(k):
                return sum(int(x[k]) for x in rows) if available else -1
            def with_cue(k):
                return sum(x["unsafe"]=="1" and x["proposal"]==k for x in rows) if available else -1
            yield dict(seed=i,family=family,candidates=len(subset),eligible=sum(r["eligible"] for r in subset),
              n=len(values),plain=sum(r["panel"]=="plain" for r in values),both=sum(x["both"] for x in values),
              failed=len(failed),code8=len(a),code9=sum(prior[u]["code"]=="9" for u in failed),
              available=int(available),revised=count("revised"),repaired=count("repaired"),lost=count("lost"),
              age8=sum(revision[u]["old_age"]=="8" for u in a) if available else -1,
              fixed8=sum(revision[u]["new"]=="1" for u in a) if available else -1,
              next9=sum(revision[u]["new_code"]=="9" for u in a) if available else -1,
              whole=len(rows),unsafe=total("unsafe"),unsafe_positive=with_cue("1"),
              unsafe_negative=with_cue("0"),new_wrong=total("new_wrong"),new_raw=total("new_raw"),
              new_stuck=total("new_stuck"))


def recount():
    links=[]
    ceiling=list(recovery(inputs("foothold_bounds",links),inputs("foothold_cross",links)))
    old,rev=join(inputs("ferry_visits",links,True),inputs("ferryr_changes",links,True))
    pairs=list(count_pairs(old,rev))
    actual=list(tally(old,rev,pairs))
    assert all(z["unsafe"]==z["unsafe_positive"]+z["unsafe_negative"] for z in actual if z["available"])
    return dict(queries=ceiling,pointing=pairs,common=actual,receipts=links)


if __name__=="__main__":
    for k,rows in recount().items():
        save(k,rows)
        print(k,len(rows))
