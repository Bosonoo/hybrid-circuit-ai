"""FLYFIRST. Publish synthetic choices, event counts and digests only."""
from collections import defaultdict
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyfirst_run as f
from flycontact_scores import report,hashed
from test_flyfirst_public import SETS,TIMES,grade
from test_flytale_public import universe


def collect():
    t=defaultdict(list)
    assert f.TIMES==TIMES and f.PANELS==tuple(SETS)
    gold=universe()
    for i in (1,2,3):
        for a in f.lab.c.OWN:
            p=f.site(Path(),i,a)
            if not(report.DATA/p/"replay.json").is_file():continue
            x,y=[report.read(p/(q+".json"))for q in ("exam","replay")]
            z=x["proof"]
            key=dict(seed=i,arm=a)
            assert z==y["proof"]and key.items()<=z.items()and z["code"]==f.code()
            base=f.lab.site(Path(),i,a)/"replay.json"
            parent=report.read(base)["proof"]
            assert z["reader"]==hashed(base)and parent["relay"]==z["model"]and parent["ref"]==z["vault"]
            arch=f.history.parent.site(Path(),i,a,"store_pair")/"repeat.json"
            assert report.read(arch)["proof"]["last"]==z["model"]and hashed(arch)==z["vault"]
            t["runs"].append(dict(**key,**{k:z[k]for k in ("vault","reader","model")},
                scripts=f.seal(json.dumps(z["code"],sort_keys=True).encode()),exam=hashed(p/"exam.json"),
                replay=hashed(p/"replay.json"),seconds=x["seconds"],again=y["seconds"]))
            for n in SETS:
                test=z["panels"][n]
                assert len(test)==12
                for b in TIMES:
                    mark=dict(**key,panel=n,wait=b)
                    seq=[]
                    for j,u in enumerate(test):
                        assert u["checked"]==parent["views"][n+"_ideal"][j]["answers"]
                        path=report.DATA/p/("%s_%02d.npy"%(n,j))
                        assert f.seal(path.read_bytes())==u["file"]
                        v=u["values"][str(b)]
                        assert len(v["before"])==len(v["after"])==48
                        assert len(v["events"])==(97 if n=="far"else 13)
                        t["blocks"].append(dict(**mark,j=j,**{k:x for k,x in u.items()if k!="values"},
                            **{k:v[k]for k in ("changed","flips","effective","all","tail","starts","full")}))
                        seq.append(v["events"])
                        for k in range(4):
                            number=j*4+k
                            def letters(field):
                                xs=v[field][12*k:12*k+12]
                                assert min(xs)>=-1 and max(xs)<6
                                return "".join("abcdefx"[s]for s in xs)
                            t["groups"].append(dict(**mark,j=number,target=gold[n][number],
                                before=letters("before"),after=letters("after")))
                    for j,values in enumerate(zip(*seq)):
                        early,late,first=map(sum,zip(*values))
                        t["events"].append(dict(**mark,j=j,early=early,late=late,first=first))
    grade(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),1200):
            report.output("flyfirst_%s_%03d.csv"%(k,1+j//1200),rows[j:j+1200])
    print("FLYFIRST",len(t["runs"]),sum(v["material"]for v in t["decision"]))


if __name__=="__main__":emit()
