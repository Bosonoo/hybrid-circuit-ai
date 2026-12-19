"""Read original responses for the registered paired interventions, with vetoes.

The two kinds of failures are intentionally distinct. An incomplete group has
no verdict. A finished experiment that hit the plateau rule lacks equal exposure
and cannot pass a comparative gate.
"""
from pathlib import Path
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from fold_scores import pull
import witness_scores
import spell_scores
import scope_scores
import north_scores

STUDIES={
    "affix":("misfold","pin"),
    "rivet":("drain","chapter"),
    "bind":("pool","chapter"),
    "weave":("chapter","chapter"),
    "weavebind":("bind","bind"),
}


def row(run,codec):
    paths=list(report.DATA.glob("v2workspace*/"+run+".json"))
    if not paths:
        return
    assert len(paths)==1
    root=paths[0].parent.relative_to(report.DATA)
    def load(name):
        ref=root/(name+run+".json")
        if (report.DATA/ref).is_file():
            return report.read(ref)
    base=pull(run,codec)
    raw=load("witness_")
    if base is None or raw is None:
        return
    info,score,req,m,r,_,_=base
    meta=load("")
    c=meta["plan"]["config"]
    a=witness_scores.one(raw,meta,run,codec.decode)
    b=load("spell_")
    sp=spell_scores.measure(run,b,meta,codec) if b else {}
    s=load("scope_")
    scope,errors=scope_scores.one(s,run,meta,codec) if s else ({},set())
    p=load("north_")
    north=north_scores.measure(p,meta,run,codec)[0] if p else {}
    return dict(info=info,config=c,mixed=score["own"],fresh=req["complete"],
                names=sum(a[k] for k in witness_scores.ROLE),quartets=a["fours"],
                witness=a["correct"],six=a["sixes"],story=score["story_words"],
                spelling=sp,scope=scope.get("correct"),north=north.get("pairs"),
                scope_risks=errors,north_risk=north.get("risk"),broad=req["unsafe"],
                old=m,extra=r)


def exposure(study,x,y,z):
    a,b,c=[r["config"] for r in (x,y,z)]
    for k in ("seed","size","parts","target","alphabet","origin","batch","length","peak",
              "clip","optimizer","brief","stop","precision","interval"):
        if study.startswith("weave") and k=="parts":
            continue
        assert a[k]==b[k]==c[k],k
    if not study.startswith("weave"):
        assert a["data"]==b["data"]==c["data"]
        assert a["count"]==b["count"]
    else:
        assert a["weave"] and b["chronicle"] and a["data"]!=b["data"]
        assert a["count"]==b["count"] and a["kind"]==b["kind"]
    if study!="affix":
        for obj in a,b,c:
            assert obj["answers"] and obj["warm"]==250 and obj["interval"]==1000
            assert obj["shares"]==([5,3,8] if obj.get("weave") else [6,5,5])
    assert a["brief"] and a["batch"]==16 and a["length"]==256 and a["origin"]
    assert a["target"]==(2000 if study=="affix" else 12000)
    return all(r["info"]["last"]==a["target"] and (
        r["info"]["replay"]==40960 if a["seed"]==1 else r["info"]["first"]==0)
        for r in (x,y,z))


def decide(study,x,y,z,timed):
    """x is the intervention, y the matched control, z the retention reference."""
    s=x["spelling"]
    def gap(k,ref=y):
        return x[k]-ref[k]
    old=len(x["old"]-z["old"])
    fresh=len(x["extra"]-z["extra"])
    risks=len(x["scope_risks"]-z["scope_risks"])
    clean=not old and not fresh
    mixed=gap("mixed",z)
    transfer=gap("fresh",z)
    retain=mixed>=-.02*640 and transfer>=-.02*320
    same=gap("names")
    four=gap("quartets")
    add_scope=add_north=add_spell=add_both=""
    if study in ("bind","weave","weavebind"):
        if any(r["scope"] is None for r in (x,y,z)):
            return
        add_scope=gap("scope")
    if study=="affix":
        if not all(q["spelling"] for q in (x,y,z)):
            return
        add_spell=s["new"]-max(q["spelling"]["new"] for q in (y,z))
        add_both=s["both"]-max(q["spelling"]["both"] for q in (y,z))
        mechanism=add_spell>=6 and min(s["familiar"],s["new"])>=.90*64
        mechanism=mechanism and add_both>=6 and s["both"]>=.8*64
        retain=mixed>=-.03*640 and transfer>=-.03*320 and gap("witness",z)>=-.03*320
        clean=clean and x["broad"]<=z["broad"]
    elif study=="rivet":
        if not s or not y["spelling"]:
            return
        add_spell=s["new"]-y["spelling"]["new"]
        mechanism=add_spell>=10 and s["three"]>=32 and x["quartets"]>=16
    elif study=="bind":
        mechanism=same>=.10*128 and four>=4 and add_scope>=.05*384
    elif study in ("weave","weavebind"):
        if x["north"] is None or y["north"] is None:
            return
        add_north=gap("north")
        mechanism=add_scope>=.05*384 and add_north>=.05*320
        clean=clean and not risks and x["broad"]<=z["broad"] and x["north_risk"]<=z["north_risk"]
    else:
        raise ValueError("unregistered test")
    return dict(names=x["names"],quartets=x["quartets"],sixes=x["six"],witness=x["witness"],
        single=s.get("new",""),both=s.get("both",""),reversal=s.get("three",""),
        scope=x["scope"],north=x["north"],mixed=x["mixed"],fresh=x["fresh"],words=x["story"],
        gain_names=same,gain_quartets=four,gain_single=add_spell,gain_both=add_both,
        gain_scope=add_scope,gain_north=add_north,retained640=mixed,retained320=transfer,
        new_literal_640=old,new_literal_320=fresh,new_scope_risk=risks if x["scope"] is not None and z["scope"] is not None else "",
        comparable=timed,criterion=mechanism,retain=retain,clean=clean,
        numeric=mechanism and retain and clean and timed)


def verdict(rows):
    if len(rows)!=3:
        return "pending"
    assert sorted(r["seed"] for r in rows)==[1,2,3]
    return "numeric screen only" if all(r["numeric"] for r in rows) else "failed"


def emit():
    from tokenizers import Tokenizer
    alphabet=report.DATA/"v2books/edition1/alphabet.json"
    if not alphabet.exists():
        return
    codec=Tokenizer.from_file(str(alphabet))
    get=lru_cache(None)(lambda name:row(name,codec))
    output=[]
    for study,(control,prior) in STUDIES.items():
        for width in ("base","wide"):
            rows=[]
            for i in (1,2,3):
                names=[k+width+str(i) for k in (study,control,prior)]
                arms=[get(name) for name in names]
                if not all(arms):
                    continue
                flag=exposure(study,*arms)
                result=decide(study,*arms,flag)
                if result is not None:
                    rows.append(dict(run=names[0],control=names[1],retention=names[2],seed=i,**result))
            decision=verdict(rows)
            if rows:
                print(study,width,len(rows),decision)
            output.extend(dict(r,group=decision) for r in rows)
    if output:
        report.output("books_interventions.csv",output)


if __name__=="__main__":
    emit()
