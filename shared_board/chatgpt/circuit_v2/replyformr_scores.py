"""REPLYFORMR. Recount the teaching comparison and verify the original proposals."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from replyform_scores import code,digest,ARMS,PRIOR
from replyformr_totals import ADAPT,OTHERS,MODES,summarize


def arm(m):return "intent"if m in ADAPT else m


def group(name):return name if name in ADAPT else "both"


def assert_same(x,y):
    assert set(x)==set(y)
    assert all(x[k]==y[k]for k in x if k!="tries")
    assert all(x["tries"][k]==y["tries"][k]for k in ("old","fixed"))


def study(t,i):
    dest=Path(f"v2replyformr{i}")
    orig=Path(f"v2replyform{i}")
    if not (report.DATA/dest/"repeat.json").exists():return
    a,b=[report.read(dest/(name+".json"))for name in ("fit","repeat")]
    proof=a["proof"]
    assert proof==b["proof"]and proof["spec"]["seed"]==i
    s=proof["spec"]
    parent=report.read(orig/"fit.json")["proof"]
    assert parent==report.read(orig/"repeat.json")["proof"]and s["old"]==digest(orig/"fit.json")
    assert code(s["files"])and s["rate"]==.003
    old=parent["spec"]
    for m in (*ADAPT,"unrelated","gru"):
        stats=proof["lessons"][m]
        data=proof["arms"][m]
        assert data["initial"]==parent["arms"][arm(m)]["initial"]!=data["final"]
        assert data["params"]==parent["arms"][arm(m)]["params"]
        assert all(stats[k]==old[k]for k in ("groups","examples","exposures","positive"))
        assert all(data["trace"][k][3]==parent["arms"][arm(m)]["trace"][k][3]for k in range(512))
        assert len(data["trace"])==512 and data["trace"][0][1]>0 and (m=="unrelated")==bool(data["shuffle"])
        assert sha256((report.DATA/dest/(m+".f32")).read_bytes()).hexdigest()==data["final"]
        t["fits"].append(dict(seed=i,mode=m,fit=digest(dest/"fit.json"),repeat=digest(dest/"repeat.json"),
               prior=s["old"],course=stats["course"],questions=stats["questions"],examples=stats["examples"],
               held=proof["triple"][group(m)]["deck"],extra=proof["four"]["deck"],exposure=stats["exposures"],
               shuffle=data["shuffle"],params=data["params"],entry=data["initial"],trained=data["final"],
               total_seconds=a["seconds"],again=b["seconds"]))
        for k,(loss,norm,right,n)in enumerate(data["trace"],1):
            assert math.isfinite(loss)and math.isfinite(norm)and 0<=right<=n
            t["learning"].append(dict(seed=i,mode=m,step=k,loss=loss,norm=norm,right=right,n=n))
    for m in MODES:
        score=proof["triple"][group(m)]
        assert score["deck"]==parent["held"]["deck"]
        for row,oldrow in zip(score["scores"],parent["held"]["scores"],strict=True):
            assert row["j"]==oldrow["j"]and row["gold"]==oldrow["gold"]
            for v,e in zip(row["turns"],oldrow["turns"],strict=True):
                assert all(v[k]==e[k]for k in ("old","fixed"))
            one,two,three=row["gold"]
            assert 0<one<two<three
            x,y,z=[v[arm(m)]for v in row["turns"]]
            t["openings"].append(dict(seed=i,mode=m,j=row["j"],to_name=one,to_title=two,to_line=three,
                                        name=x,title=y,line=z))
        if m in ("wording","late"):continue
        for row in proof["four"]["scores"]:
            one,two,three,end=row["gold"]
            assert end==-1 and 0<one<two<three
            x,y,z,v=[r[arm(m)]for r in row["turns"]]
            t["offered"].append(dict(seed=i,mode=m,j=row["j"],to_name=one,to_title=two,to_line=three,
                                        to_complete=end,name=x,title=y,line=z,complete=v))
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
        assert set(d["rows"])==set(ADAPT)
        assert all(set(d["rows"][k])==set(first["panels"])for k in ADAPT)and len(first["panels"])==14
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
                    assert set(rec["tries"])==set(ARMS)
                    for m in MODES:
                        new=d["rows"][group(m)][key][j][slot]
                        assert_same(rec,new)
                        out=new["tries"][arm(m)]
                        t["turns"].append(dict(**identity,kind=kind,d=idx,j=j,slot=slot,mode=m,cut=out["cut"],
                            before=rec["driver"],query=rec["question"],valid=rec["supplied"],word=rec["word"],
                            blocked=rec["blocked"],right=out["right"],after=out["after"],stop=out["stop"],
                            out=out["fingerprint"]))
    summarize(t,i)


def results(seeds=(1,2,3)):
    t=defaultdict(list)
    for i in seeds:study(t,i)
    return t


def emit():
    t=results()
    for key,items in t.items():
        for j in range(0,len(items),1500):
            report.output(f"replyformr_{key}_{1+j//1500:02d}.csv",items[j:j+1500])
    print("REPLYFORMR",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
