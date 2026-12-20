"""Check free answers first, keep all model outputs local, then score ranking probes."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ribbon_port import SheetAlphabet
from refrain_cases import simple
from rollcall_cases import inputs,header,alphabet,TRIALS,KEYS,QUESTIONS,COMMON,CAP,OLD,FRAMES
from rollcall_run import TOL,source,signature,DECKS,PHASES


def classify(piece,answer,truth,decode,at):
    if piece==3:
        return "early_end"
    if at==len(truth)-1:
        return "past_end"
    frag=decode([piece])
    if at==0 and frag[:1].isspace():
        return "space"
    if frag.lower()==decode([truth[at]]).lower():
        return "case"
    if frag.isalpha():
        return "letters"
    if frag.strip().isalpha():
        return "word"
    if frag and frag.isspace():
        return "blank"
    return "symbol"


def rank_detail(row,true,actual,expected,mask,decode):
    trace=row["trace"]
    assert all(len(v)==len(true) for v in trace.values())
    guess=row["greedy"]
    emitted=guess["ids"]+([3] if guess["reason"]=="end" else [])
    assert (len(emitted)==CAP or guess["reason"]=="end") and len(emitted)<=CAP
    assert all(mask[q] for q in emitted+true) and actual==decode(guess["ids"])
    assert (len(guess["ids"])==CAP)==(guess["reason"]=="limit")
    n=len(true)
    for k in range(n):
        rank=trace["rank"][k]
        reach=trace["printable"][k]
        best=trace["best"][k]
        visible=trace["visible"][k]
        assert 1<=reach<=rank<=4096 and mask[visible]
        assert (rank==1)==(best==true[k]) and (reach==1)==(visible==true[k])
        assert trace["logp"][k]<=trace["bounded"][k]+1.e-9<=1.e-8
        assert math.isfinite(trace["logp"][k])
        assert trace["gap"][k]>=0 and (rank>1 or trace["gap"][k]==0)
        top=trace["top"][k]
        val=trace["scores"][k]
        assert len(set(top))==len(val)==5 and val==sorted(val,reverse=True)
        if val[0]>val[1]:
            assert best==top[0]
    step=next((i for i,(a,b) in enumerate(zip(emitted,true)) if a!=b),None)
    assert (step is None)==(emitted==true)
    pos=n-1 if step is None else step
    assert emitted[:pos+1]==trace["visible"][:pos+1]
    assert abs(sum(trace["logp"])-row["likelihood"][0])<1.e-8
    wrong=step is not None
    fail=classify(emitted[pos],actual,true,decode,pos) if wrong else "none"
    valid=guess["reason"]=="end"
    exact=valid and simple(actual)==simple(expected)
    full=valid and actual==expected
    return dict(correct=int(exact),surface=int(full),contacts=int(not wrong),
                case_only=int(valid and not full and actual.lower()==expected.lower()),
                leading_only=int(valid and not full and actual.lstrip()==expected),
                space_first=int(actual[:1].isspace()),blocked=int(guess["blocked"]>0),
                piece_failure=fail,first_loss=int(wrong and pos==0),starts_wrong=int(not exact and pos==0),
                wrong_at=pos if wrong else -1,width=n-1,first_rank=trace["rank"][0],
                first_printable=trace["printable"][0],first_prob=math.exp(trace["logp"][0]),
                lost_rank=trace["rank"][pos] if wrong else 0,
                lost_visible=trace["printable"][pos] if wrong else 0,
                lost_top5=int(wrong and trace["rank"][pos]<=5),
                lost_prob=math.exp(trace["logp"][pos]) if wrong else 0,
                competing_prob=math.exp(trace["logp"][pos]+trace["gap"][pos]) if wrong else 0,
                last_rank=trace["rank"][-1],worst_rank=max(trace["rank"]),
                first_gap=trace["gap"][0],printable_prob=math.exp(sum(trace["bounded"])))


def details(entry,rows,i,codec,mask,names):
    expected=rows[i]["expected"]
    given=entry["greedy"]["text"]
    true=[u+8 for u in codec.encode(expected).ids]+[3]
    def decode(z):
        return codec.decode([v-8 for v in z])
    body=rank_detail(entry,true,given,expected,mask,decode)
    yes,no=entry["likelihood"]
    assert max(yes,no)<=0 and math.isfinite(yes-no)
    group=entry["many"]
    body.update(opposite=int(entry["greedy"]["reason"]=="end" and
                             simple(given)==simple(rows[i^1]["expected"])),
                prefer=int(yes>no),whole=math.exp(yes),margin=yes-no,
                rank32=0,top32=0,separation=0,secure=0)
    if names:
        assert len(group)==32 and all(math.isfinite(p) and p<=0 for p in group)
        assert abs(yes-group[0])<TOL
        # Count a tie against the target and report the count with extra headroom.
        u=group[0]-max(group[1:])
        body.update(rank32=1+sum(t>=group[0] for t in group[1:]),top32=int(u>0),
                    separation=u,secure=int(u>2*TOL))
    else:
        assert not group
    return body


def rollup(block):
    assert len(block) in (12,24)
    errors=[r for r in block if r["wrong_at"]>=0]
    def middle(k,src=block):
        return median(r[k] for r in src) if src else ""
    fields=("correct","surface","contacts","case_only","leading_only","space_first",
            "blocked","first_loss","starts_wrong","lost_top5","opposite","prefer","top32","secure")
    result={k:sum(r[k] for r in block) for k in fields}
    for name in ("early_end","past_end","space","case","letters","word","blank","symbol"):
        result["lost_"+name]=sum(r["piece_failure"]==name for r in errors)
    result.update(n=len(block),different=len(errors),median_rank1=middle("first_rank"),
                  median_visible1=middle("first_printable"),median_start=middle("first_prob"),
                  median_lost_rank=middle("lost_rank",errors),median_lost_prob=middle("lost_prob",errors),
                  median_wrong_winner=middle("competing_prob",errors),median_end_rank=middle("last_rank"),
                  median_worst=middle("worst_rank"),median_whole=middle("whole"),
                  median_printable=middle("printable_prob"),median_margin=middle("margin"),
                  median_rank32=middle("rank32") if block[0]["rank32"] else "",
                  median_separation=middle("separation") if block[0]["rank32"] else "")
    return result


def verdict(panels):
    votes={}
    for k in KEYS:
        a,b,c=[panels["fresh",k,v]["correct"] for v in ("now","user","reset")]
        votes[k]=int(a>=20 and b>=20 and c<=1)
    ok=all(votes.values())
    keep,hit,reset,swap=[panels["original","name",v] for v in ("restore","user","reset","swap")]
    top=hit["top32"]
    return dict(**votes,all_fresh=int(ok),user32=top,user_free=hit["correct"],
                diagnostic=int(top>=18 and top-hit["correct"]>=8),
                earlier_help=int(keep["median_whole"]>hit["median_whole"]),
                first_majority=int(hit["starts_wrong"]*2>hit["n"]-hit["correct"]),
                reset32=reset["top32"],swapped32=swap["top32"])


def verify_pool(root,doc,codec):
    assert doc["header"]==header(root)
    pool=doc["pool"]
    assert signature(pool)==doc["items"] and len(doc["observations"])==6
    for row in doc["observations"]:
        assert not any(row["known"].values())
    seen=set(OLD)
    for name in OLD:
        options=pool["foil"][name]
        seq=codec.encode(name).ids
        assert options["available"]>=33 and len(options["choices"])==31
        for foil in options["choices"]:
            assert foil not in seen and len(name)==len(foil)
            chain=codec.encode(foil).ids
            assert len(seq)==len(chain) and chain[0]==seq[0]
            seen.add(foil)
    for k in KEYS:
        rows=inputs(pool,"fresh",k)
        assert len({x["expected"] for x in rows})==12
        for i in range(0,12,2):
            a,b=rows[i:i+2]
            assert a["text"].replace(a["expected"],"@")==b["text"].replace(b["expected"],"@")
        assert not set(pool["fresh"][k])&seen
    return pool

def verify_fit(root,sub,meta,doc,codec,mask,tables):
    info=report.read(sub/"result.json")
    cfg=info["settings"]
    assert all(cfg[k]==v for k,v in meta.items())
    assert cfg["settings"]==signature(doc) and cfg["code"]==source() and cfg["tolerance"]==TOL
    tag=sub.name.removeprefix("v2rollcall")
    pre=Path("v2satchel"+tag)
    ref=report.read(pre/"result.json")
    raw=(root/pre/"rows.private").read_bytes()
    assert cfg["receipt"]==ref["private"]==sha256(raw).hexdigest()
    assert cfg["proof"]==ref["settings"]["proof"]
    old=json.loads(raw)
    raw=(root/sub/"rows.private").read_bytes()
    assert sha256(raw).hexdigest()==info["private"]
    data=json.loads(raw)
    assert len(data)==info["blocks"]==72
    pool=doc["pool"]
    panels={}
    drift=[]
    for deck in DECKS:
        for key in KEYS:
            rows=inputs(pool,deck,key)
            for mode in COMMON:
                group=[]
                fields=dict(**meta,deck=deck,attribute=key,condition=mode)
                for form in (0,1):
                    site=key+str(form)+"_"+mode
                    entries=data[deck+"_"+site]
                    assert len(entries)==12
                    part=[]
                    for i,q in enumerate(entries):
                        if deck=="original":
                            p=old[site][i]
                            assert q["greedy"]==p["greedy"]
                            drift.extend(abs(x-y) for x,y in zip(p["likelihood"],q["likelihood"],strict=True))
                        if mode=="reset":
                            assert q["greedy"]==entries[0]["greedy"]
                        rec=details(q,rows,i,codec,mask,deck=="original" and key=="name")
                        part.append(rec)
                        if deck=="original" and key=="name":
                            tables["names_"+meta["phase"]].append(dict(**fields,form=form,index=i,**rec))
                    group.extend(part)
                    tables["questions"].append(dict(**fields,form=form,**rollup(part)))
                summary=rollup(group)
                panels[deck,key,mode]=summary
                tables["panels"].append(dict(**fields,**summary))
    assert len(drift)==864 and max(drift)<TOL
    tables["settings"].append(dict(**meta,seconds=info["seconds"],blocks=info["blocks"],
           drift=max(drift),private=info["private"],pool=cfg["settings"],original=cfg["receipt"],
           weight=cfg["proof"]["sha256"],tol=TOL,**cfg["code"]))
    tables["decisions"].append(dict(**meta,**verdict(panels)))


def emit():
    root=report.DATA
    path=Path("v2rollcallpool/sources.json")
    if not (root/path).exists():
        return
    doc=report.read(path)
    codec=alphabet(root)
    mask=SheetAlphabet(root/"v2books/edition1/alphabet.json").mask
    pool=verify_pool(root,doc,codec)
    tables=defaultdict(list)
    for j,v in enumerate(OLD):
        options=pool["foil"][v]
        tables["alternatives"].append(dict(index=j,width=len(codec.encode(v).ids),
                 letters=len(v),available=options["available"],mean_gap=options["average"],
                 max_gap=options["maximum"],pool=doc["items"],frequency=doc["counts"]))
    for row,version in zip(doc["observations"],doc["header"]["files"],strict=True):
        assert [row["seed"],row["course"]]==version[:2]
        tables["sources"].append(dict(seed=row["seed"],course=row["course"],turns=row["turns"],
                  contacts=row["contacts"],original_name_mentions=sum(row["known"].values()),
                  stream=version[2]))
    for arm in TRIALS:
        for seed in (1,2,3):
            for phase in PHASES:
                sub=Path("v2rollcall"+phase+arm+str(seed))
                if not (root/sub/"result.json").exists():
                    continue
                meta=dict(arm=arm,phase=phase,seed=seed)
                verify_fit(root,sub,meta,doc,codec,mask,tables)
    print("ROLLCALL",len(tables["decisions"]),"replays",len(tables["panels"]),"groups")
    for name,rows in tables.items():
        if rows:
            report.output("rollcall_"+name+".csv",rows)


if __name__=="__main__":
    emit()
