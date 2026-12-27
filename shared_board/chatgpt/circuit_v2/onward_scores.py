"""ONWARD. Reduce private answer tapes to public outcome codes, pair and replay checks."""
import csv,json,re,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import onward as o
import report
from wayfarer_scores import sha,code,stamp
from test_wayfarer_public import table

DECK="6531abbb917f1e687a810060e60d8c93930b079b417e38f26185a421d90405ce"
HERE=Path(__file__).resolve().parent
alphabet=o.t.LETTERS
assert o.t.c.seal(o.cases())==DECK


def mark(x):
    assert re.fullmatch(r"[0-9a-f]{64}",x)
    return x


def pair(flags):
    assert len(flags)==270
    return sum(bool(x and y)for x,y in zip(flags[::2],flags[1::2],strict=True))


def derive(rows):
    assert len(rows)==270
    deck=o.t.seats()[2]
    sl=o.cases()
    for j,(r,(a,b))in enumerate(zip(rows,sl,strict=True)):
        assert (r["first_i"],r["next_i"],r["j"])==(a,b,j)
        assert (r["start"],r["middle"],r["end"])==(deck[a][0],deck[a][2],deck[b][2])
        assert deck[b][0]==r["middle"] and r["end"]!=rows[j^1]["end"]
        assert all(-3<=r[k]<23 for k in o.BRANCH)
        assert r["inter"]in (0,1,2) and r["inter_len"]in range(1,13)
        assert r["inter"]!=0 or r["inter_len"]==1
        assert r["inter"]!=2 or r["inter_len"]==12
        for k in ("empty0","empty1"):
            assert r[k]==rows[j^1][k]
        if r["first"]==r["middle"]:
            assert (r["echo"],r["there"],r["take"])==(r["live"],r["true0"],r["true1"])
    out=[]
    ok=[r["first"]==r["middle"]for r in rows]
    for lane in o.BRANCH[1:]:
        x=[r[lane]for r in rows]
        right=[v==r["end"]for v,r in zip(x,rows)]
        eligible=[lane!="echo"or r["first"]>=0 for r in rows]
        second=[a and b for a,b in zip(right,eligible)]
        both=[a and b for a,b in zip(ok,second)]
        held=[a and r["inter"]==0 for a,r in zip(both,rows)]
        donor=[v==rows[j^1]["end"] for j,v in enumerate(x)]
        ordinary=lane in o.FREE
        paired=pair(both)
        base="take"if lane.endswith("1")or lane=="take"else "there"
        reset="empty1"if base=="take"else "empty0"
        without=[p and r[reset]==r["end"]for r,p in zip(rows,ok)]
        assisted="true"+lane[-1]if lane.startswith("other")else base
        reference=[r[assisted]==r["end"]for r in rows]
        shifts=sum(a and b for a,b in zip(reference,donor))
        reset_pair=pair(without)
        assert reset_pair==0
        out.append(dict(branch=lane,ordinary=int(ordinary),cases=270,twins=135,first=sum(ok),
             startup_pairs=pair(ok),silent=sum(r["inter"]==0 for r in rows),
             inter_reply=sum(r["inter"]==1 for r in rows),inter_unfinished=sum(r["inter"]==2 for r in rows),
             eligible=sum(eligible),next_correct=sum(second),next_pairs=pair(second),
             first_and_next=sum(both),both_pairs=paired,silent_joint=sum(held),silent_pairs=pair(held),
             premature=x.count(-2),tie=x.count(-3),other_invalid=x.count(-1),
             valid=sum(v>=0 for v in x),same_as_first=sum(v>=0 and v==r["first"]for v,r in zip(x,rows)),
             same_as_middle=sum(v==r["middle"]for v,r in zip(x,rows)),
             same_as_start=sum(v==r["start"]for v,r in zip(x,rows)),
             same_valid_pair=sum(a==b and a>=0 for a,b in zip(x[::2],x[1::2])),
             donor=sum(donor),donor_pair=pair(donor),truth_to_donor=shifts,compare=assisted,
             repaired=sum(a and not b for a,b in zip(both,reference)),
             spoiled=sum(a and b and not c for a,b,c in zip(ok,reference,both)),
             reset_joint=sum(without),reset_pairs=reset_pair,
             useful=int(lane in ("there","take") and paired>=108 and paired-reset_pair>27
                        and sum(both)-sum(without)>54),
             follows=int(lane.startswith("other") and sum(donor)>=216)))
    return out


def private(out,i,a):
    base=out/f"v2wayfarer{i}"
    d,=[q for q in (base/a,*base.glob("leased_"+a+"_*"))if(q/"return.json").is_file()]
    x,orig,past=same(d)
    code(x["scripts"])
    parent=mark(x["ref"]["whole"])
    assert x["ref"]["seed"]==i and x["ref"]["split"]==a
    assert x["ref"]["receipt"]==sha(d/"return.json")
    result=out/f"v2onward{i}"/a
    q,ex,rp=same(result)
    assert q["ticks"]>0
    alpha=q["alphabet"]
    assert len(alpha)==len(set(alpha))==23 and min(alpha)>3
    cfg=q["config"]
    assert cfg["writer"]==parent and cfg["source"]==orig and cfg["prior"]==past
    assert cfg["deck"]==DECK and cfg["seed"]==i and cfg["arm"]==a
    assert cfg["code"]==sha(HERE/"onward.py")and cfg["script"]==stamp(x["scripts"])
    tag=dict(seed=i,arm=a)
    check=dict(**tag,exam=ex,repeat=rp,original=orig,prior=past,writer=parent,
               course=DECK,reader=cfg["code"],inputs=stamp(cfg),ticks=q["ticks"],records=stamp(q["records"]))
    rows=[]
    deck=o.t.seats()[2]
    archive=x["panels"]["0"]["reply"]
    for j,((m,n),entry)in enumerate(zip(o.cases(),q["records"],strict=True)):
        replies=entry["replies"]
        assert set(replies)==set(o.BRANCH)
        for raw,rt,w,wt,e,et in replies.values():
            assert min(raw,w,e)>=0 and all(v in(0,1)for v in (rt,wt,et))
        assert replies["first"]==archive[m]
        inter=entry["interrupt"]
        assert 3 not in inter[:-1] and min(inter)>=0
        silent=0 if inter==[3]else 1 if inter[-1]==3 else 2
        rows.append(dict(**tag,j=j,first_i=m,next_i=n,start=deck[m][0],middle=deck[m][2],
               end=deck[n][2],inter=silent,inter_len=len(inter),
               **{k:o.parse(replies[k],alpha)for k in o.BRANCH},
               first_raw=stamp(archive[m]),record=stamp(entry),state=mark(entry["saved"])))
    return check,rows


def receipt(path):
    raw=path.read_bytes()
    return json.loads(raw)["proof"],sha(path)


def same(path):
    q,a=receipt(path/"exam.json")
    rep,b=receipt(path/"repeat.json")
    assert q==rep
    return q,a,b


def emit(out):
    data=defaultdict(list)
    for i in (1,2,3):
        for a in o.ARMS:
            if not(out/f"v2onward{i}"/a/"repeat.json").exists():continue
            check,cases=private(out,i,a)
            data["checks"].append(check)
            data["items"].extend(cases)
            data["scores"].extend(dict(seed=i,arm=a,**v)for v in derive(cases))
    assert data
    for key,rows in data.items():
        for j in range(0,len(rows),500):
            report.output(f"onward_{key}_{j//500+1:03d}.csv",rows[j:j+500])


def read(key):
    for f in sorted((HERE/"metrics").glob(f"onward_{key}_???.csv")):
        with f.open(encoding="utf-8")as fh:
            for row in csv.DictReader(fh):
                yield {k:int(v) if len(v)<18 and v.lstrip("-").isdigit()else v for k,v in row.items()}


def fixtures():
    alpha=list(range(100,123))
    assert [o.parse(q,alpha)for q in ([10,0,120,0,3,0],[10,0,89,0,3,0],
                                [10,0,120,0,1,0],[10,0,3,0,3,0],[10,0,120,1,3,0])]==[20,-1,-1,-2,-3]
    z=o.t.seats()[2]
    seq=o.cases()
    rows=[]
    for j,(m,n)in enumerate(seq):
        r=dict(first_i=m,next_i=n,j=j,start=z[m][0],middle=z[m][2],end=z[n][2],inter=0,inter_len=1)
        r.update({k:r["end"]for k in o.BRANCH})
        r.update(first=r["middle"],empty0=-2,empty1=-2,other0=z[seq[j^1][1]][2],other1=-1)
        rows.append(r)
    f={u["branch"]:u for u in derive(rows)}
    assert f["there"]["useful"]==f["take"]["useful"]==f["other0"]["follows"]==1
    assert f["other0"]["truth_to_donor"]==270 and f["other1"]["follows"]==0
    for j,row in enumerate(rows):
        if j%2==0:row["first"]=-2
    f={u["branch"]:u for u in derive(rows)}
    assert f["there"]["both_pairs"]==0 and f["echo"]["eligible"]==135
    assert f["there"]["next_correct"]==270 and f["there"]["useful"]==0
    print("ONWARD outcomes and controls checked")


def public():
    checks=list(read("checks"))
    items=list(read("items"))
    scores=list(read("scores"))
    ident=lambda v:(v["seed"],v["arm"])
    ref={(ident(q),q["j"]):q for q in table("responses")if q["form"]==0}
    orig={ident(q):q for q in table("checks")if q["part"]==0}
    writers={ident(q):q for q in table("writers")}
    keys={ident(q)for q in checks}
    assert len(keys)==len(checks)>0
    assert keys=={ident(q)for q in scores}=={ident(q)for q in items}
    for q in checks:
        key=ident(q)
        group=[v for v in items if ident(v)==key]
        assert orig[key]["exam"]==q["original"] and orig[key]["repeat"]==q["prior"]
        assert q["writer"]==writers[key]["whole"] and q["course"]==DECK
        assert q["reader"]==sha(HERE/"onward.py")
        for row in group:
            mark(row["state"])
            mark(row["record"])
            p=ref[key,row["first_i"]]
            assert p["reply"]==row["first_raw"] and p["complete"]==int(row["first"]==row["middle"])
        result=derive(group)
        assert result==[{k:n for k,n in v.items()if k not in ("seed","arm")}for v in scores if ident(v)==key]
        print(*key,[(v["branch"],v["first"],v["next_correct"],v["first_and_next"],v["both_pairs"])
                    for v in result if v["branch"]in("there","take","live","separate","echo","interrupted")])
    print("ONWARD checked",len(keys),"writers",len(items),"histories")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["check"]:fixtures()
    elif sys.argv[1:]==["test"]:public()
    else:
        assert len(sys.argv)==2
        emit(Path(sys.argv[1]))
