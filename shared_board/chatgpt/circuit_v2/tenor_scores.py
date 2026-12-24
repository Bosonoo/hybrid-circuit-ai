"""TENOR. Hash and recount every fitted and replayed branch."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from replyform_scores import digest,code,PRIOR
from replyformr_scores import assert_same
from tenor_totals import ARMS,LEVELS,RESERVED,CONTROL,tally


def study(t,i):
    dest=Path(f"v2tenor{i}")
    orig=Path(f"v2replyform{i}")
    root=Path(f"v2replyformr{i}")
    if not (report.DATA/dest/"repeat.json").exists():return
    a,b=[report.read(dest/(name+".json"))for name in ("fit","repeat")]
    proof=a["proof"]
    assert proof==b["proof"]and proof["spec"]["seed"]==i
    spec=proof["spec"]
    old=report.read(root/"fit.json")["proof"]
    assert old==report.read(root/"repeat.json")["proof"]and code(spec["files"])
    assert spec["parent"]==digest(root/"fit.json")and spec["recheck"]==digest(root/"repeat.json")
    assert spec["batch"]==32 and spec["epochs"]==16 and spec["rate"]==.003
    assert spec["posts"]==5120 and spec["positive"]==3072 and sum(spec["exposure"])==spec["offered"]
    assert proof["held"]["triple"]["deck"]==old["triple"]["both"]["deck"]
    assert proof["held"]["four"]["deck"]==old["four"]["deck"]
    assert proof["arms"]["joint"]["initial"]==old["arms"]["both"]["initial"]
    for m in ARMS:
        x=proof["arms"][m]
        assert x["inert"]==({"question.weight_hh":192}if m=="gru"else {})
        assert x["initial"]!=x["final"]and len(x["trace"])==512
        assert x["final"]==sha256((report.DATA/dest/(m+".f32")).read_bytes()).hexdigest()
        t["fits"].append(dict(seed=i,mode=m,fit=digest(dest/"fit.json"),repeat=digest(dest/"repeat.json"),
             prior=spec["parent"],course=spec["course"],questions=spec["questions"],posts=spec["posts"],
             exposure=spec["offered"],positive=spec["positive"],parameters=x["params"],initial=x["initial"],
             inactive=sum(x["inert"].values()),trained=x["final"],shuffle=x["shuffle"],weight=x["balance"],
             **dict(zip(("short","medium","sentence","story","additional"),spec["exposure"],strict=True)),
             **{k:proof["held"][k]["deck"]for k in RESERVED},seconds=a["seconds"],again=b["seconds"]))
        for step,(loss,extra,norm,right,n)in enumerate(x["trace"],1):
            assert all(math.isfinite(f)for f in (loss,extra,norm))and 0<=right<=n
            assert step>1 or norm>0
            t["learning"].append(dict(seed=i,mode=m,step=step,loss=loss,scope=extra,norm=norm,right=right,n=n))
    for test in RESERVED:
        for row in proof["held"][test]["rows"]:
            fixed=-2
            if test=="triple":
                earlier=old["triple"]["both"]["scores"][row["j"]]
                assert earlier["j"]==row["j"] and earlier["gold"]==row["truth"]
                fixed,={z["fixed"]for z in earlier["turns"]}
            sizes=LEVELS if test!="triple"else LEVELS[:3]
            for mode in ARMS:
                d=row["scores"][mode]
                vals=dict(seed=i,test=test,mode=mode,j=row["j"],body=row["body"],
                         query=row["questions"],article=row["article"],length=row["n"],fixed=fixed)
                for key,actual,wanted,choice in zip(sizes,d["chosen"],row["truth"],d["belief"],strict=True):
                    vals[key]=actual
                    vals["to_"+key]=wanted
                    vals["belief_"+key]=choice
                if test=="triple":vals.update(full=-2,to_full=-2,belief_full=-2)
                vals.update(restore_short=d.get("long_to_short",-2),restore_long=d.get("short_to_long",-2),off=d.get("off",-2))
                t["openings"].append(vals)
    for source in ("linked","twice"):
        p=dest/source
        if not (report.DATA/p/"replay.json").exists():continue
        x,y=[report.read(p/(name+".json"))for name in ("exam","replay")]
        d=x["proof"]
        assert d==y["proof"]and d["seed"]==i and d["parent"]==source and code(d["files"])
        assert d["fit"]==digest(dest/"fit.json") and d["repeated"]==digest(dest/"repeat.json")
        prior=report.read(orig/source/"exam.json")["proof"]
        assert prior==report.read(orig/source/"replay.json")["proof"]
        assert d["original"]==digest(orig/source/"exam.json")and d["confirmed"]==digest(orig/source/"replay.json")
        root=Path(f"v2writelink{i}")/source
        first,second=[report.read(root/(key+".json"))["proof"]for key in ("exam","replay")]
        assert d["prior"]==digest(root/"exam.json") and d["restored"]==digest(root/"replay.json")
        assert first==second and all(d[k]==prior[k]==first[k]for k in ("net","panels","deck"))
        assert set(d["rows"])==set(first["panels"])and len(first["panels"])==14
        identity=dict(seed=i,parent=source)
        t["cases"].append(dict(**identity,exam=digest(p/"exam.json"),replay=digest(p/"replay.json"),
               previous=d["original"],confirmed=d["confirmed"],prior=d["prior"],repeated=d["restored"],
               checked=d["fit"],writer=d["net"],deck=d["deck"],seconds=x["seconds"],again=y["seconds"]))
        for key,block in sorted(prior["rows"].items()):
            report.read(root/(key+".json"))
            assert digest(root/(key+".json"))==first["panels"][key]and len(block)==12
            kind,k=key.split("_")
            idx=int(k)
            for j,steps in enumerate(block):
                assert set(steps)==(set(PRIOR)if kind=="retained"else
                        {"job","hello","story","name"}if kind=="return"else{"story","name"})
                for slot,rec in steps.items():
                    assert set(d["rows"][key][j][slot]["tries"])==set(CONTROL+ARMS)
                    for m in CONTROL+ARMS:
                        new=d["rows"][key][j][slot]
                        assert_same(rec,new)
                        out=new["tries"][m]
                        t["turns"].append(dict(**identity,kind=kind,d=idx,j=j,slot=slot,mode=m,cut=out["cut"],
                            before=rec["driver"],query=rec["question"],valid=rec["supplied"],word=rec["word"],
                            blocked=rec["blocked"],right=out["right"],after=out["after"],stop=out["stop"],
                            out=out["fingerprint"]))
    tally(t,i)


def results(seeds=(1,2,3)):
    t=defaultdict(list)
    for i in seeds:study(t,i)
    return t


def emit():
    t=results()
    for key,items in t.items():
        for j in range(0,len(items),1500):
            report.output(f"tenor_{key}_{1+j//1500:02d}.csv",items[j:j+1500])
    print("TENOR",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
