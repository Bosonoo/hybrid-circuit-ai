"""Independent scoring and location of excess errors. No inference-time feedback."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from book_train import signature,digest
from interline_run import source,STUDY,panel,P,LIMIT,FAMILIES,lock
from quarters_cases import alphabet,KEYS
from quarters_scores import summary,private,answer
from ribbon_port import SheetAlphabet
from refrain_cases import simple

FAIL=("missing","access","speech")


def spells(codes,gold,codec):
    assert len(codes)==P and all(0<=i<4096 for i in codes)
    if 3 not in codes:
        return False
    end=codes.index(3)
    if end==0 or min(codes[:end])<8:
        return False
    return simple(codec.decode([n-8 for n in codes[:end]]))==simple(gold)


def examine(record,case,codec,answer_row):
    r=KEYS.index(case["read"])
    value=case["truth"]
    p=record["prob"]
    assert len(p)==5 and abs(sum(p)-1)<1.e-5 and min(p)>=0 and max(p)<=1.
    assert len(record["rows"])==len(record["peaks"])==4
    assert all(len(v)==P and max(map(abs,v))<=1.00001 for v in record["peaks"])
    hits=[spells(idxs,value,codec) for idxs in record["rows"]]
    correct=bool(answer_row["correct"])
    chosen=max(range(4),key=lambda j:p[j])
    read=p[chosen]>=LIMIT
    routed=chosen==r and read
    fault=("none" if correct else "missing" if not hits[r] else "access" if not routed else "speech")
    return dict(written=int(hits[r]),elsewhere=sum(hits)-int(hits[r]),address=r,
                actual=chosen,contact=p[chosen],target=p[r],idle=p[-1],routed=int(routed),
                wrong=int(read and chosen!=r),stale=int(spells(record["rows"][r],case["old"],codec)),
                miss=fault)


def grade(t,root,folder,cfg,site,head,codec,mask):
    doc,pairs=private(folder,site,cfg)
    detail=doc["detail"]
    assert detail["n"]==192
    if site in ("main","novel"):
        raw=report.read(root/"settings.json")
        assert raw["origin"]==cfg["origin"]
        old,values=private(root,site,raw)
        assert detail["before"]==old["detail"]["before"]
        assert detail["body"]==old["detail"]["underlying"]
        assert old["private"]==detail["earlier"] and values["live"]==pairs["answers"]
    else:
        assert not detail["earlier"]
    rows=[]
    for j,(d,x,record) in enumerate(zip(panel(site),pairs["answers"],pairs["diagnostic"],strict=True)):
        a=answer(x,d["truth"],codec,mask)
        record=examine(record,d,codec,a)
        offered=a["end"] and simple(x["text"])==simple(d["alternative"])
        rows.append(dict(**head,site=site,group=j//4,branch=d["branch"],main=d["main"],
                 read=d["read"],delay=d["delay"],offered=int(offered),**a,**record))
    t["details_"+head["family"]+str(head["seed"])].extend(rows)
    result=summary(rows)
    failure=Counter(x["miss"] for x in rows)
    assert failure["none"]==result["correct"]
    counts={k:failure[k] for k in FAIL}
    counts.update({k:sum(x[k] for x in rows) for k in ("written","routed","wrong","stale")})
    counts.update(saved_elsewhere=sum(x["miss"]=="missing" and x["elsewhere"]>0 for x in rows))
    stats=dict(**head,site=site,**result,**counts,seconds=doc["seconds"],
            receipt=doc["private"],replayed=detail["earlier"],state=detail["before"],body=detail["body"])
    t["panels"].append(stats)
    return stats,rows


def deltas(t,head,sections):
    base,rows=sections["main"]
    other=sections["novel"][0]
    d=base["all_four"]-sections["values"][0]["all_four"]
    changed=sections["wording"][0]["all_four"]-other["all_four"]
    most=min(STUDY[1:6],key=lambda name:sections[name][0]["all_four"])
    for k,(stats,alt) in sections.items():
        if k=="main":
            continue
        diff=base["all_four"]-stats["all_four"]
        gap=base["correct"]-stats["correct"]
        excess={f:stats[f]-base[f] for f in FAIL}
        assert sum(excess.values())==gap
        lost=sum(i["correct"] and not j["correct"] for i,j in zip(rows,alt,strict=True))
        gained=sum(j["correct"] and not i["correct"] for i,j in zip(rows,alt,strict=True))
        assert gap==lost-gained
        met=bool(diff>=8 and diff>=d+5)
        t["switch"].append(dict(**head,site=k,drop=diff,answers=gap,lost=lost,gained=gained,
             conditions=int(met),**excess,
             **{f+"_primary":int(met and gap>0 and 2*excess[f]>gap) for f in FAIL}))
    out=dict(**head,values=d,values_in_new=changed,other=base["all_four"]-sections["wording"][0]["all_four"],
         interaction=changed-d,largest=most,through=int(all(v[0]["through"] for v in sections.values())))
    t["decisions"].append(out)


def emit():
    sig=lock()
    t=defaultdict(list)
    codec=alphabet(report.DATA)
    mask=SheetAlphabet(report.DATA/"v2books/edition1/alphabet.json").mask
    for family in FAMILIES:
        for seed in (1,2,3):
            tag=family+str(seed)
            folder=Path("v2interline"+tag)
            if not (report.DATA/folder/"settings.json").exists():
                continue
            cfg=report.read(folder/"settings.json")
            assert (cfg["family"],cfg["seed"],cfg["kind"])==(family,seed,"shown")
            assert cfg["code"]==source() and cfg["tests"]==sig and tuple(cfg["sites"])==STUDY
            assert cfg["cpu"] and cfg["length"]==P and cfg["drive"]==LIMIT
            root=Path("v2tapestryshown"+tag)
            assert cfg["origin"]==report.read(root/"settings.json")["origin"]
            assert cfg["origin"]["drive"]==digest(report.DATA/("v2tapestryfit"+tag)/"shown.f32")
            meta=dict(family=family,seed=seed)
            t["settings"].append(dict(**meta,config=signature(cfg),tests=sig,model=cfg["origin"]["sha256"],
                             row=cfg["origin"]["drive"],**cfg["code"]))
            results={}
            for site in STUDY:
                if (report.DATA/folder/(site+".json")).is_file():
                    results[site]=grade(t,root,folder,cfg,site,meta,codec,mask)
            if len(results)==len(STUDY):
                deltas(t,meta,results)
    for family in FAMILIES:
        for site in STUDY[1:]:
            rows=[z for z in t["switch"] if z["family"]==family and z["site"]==site]
            if len(rows)==3:
                t["evidence"].append(dict(family=family,site=site,
                  **{k:min(v[k] for v in rows) for k in ("conditions",*(f+"_primary" for f in FAIL))}))
    for k,rows in t.items():
        if rows:
            report.output("interline_"+k+".csv",rows)
    print("INTERLINE",len(t["settings"]),"setups",len(t["panels"]),"panels",len(t["decisions"]),"comparisons")


if __name__=="__main__":
    emit()
