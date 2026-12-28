"""Check both private SETTYPE passes before releasing anonymous numerical records."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from settype_run import (cases,folder,MODES,scripts,read,pin,sha,source,SETS,check_refs)
from playhouse_visits import evaluate
from report import output
import settype_counts as public


def report(home):
    slots={k:[]for k in public.RAW}
    assert public.MODES==MODES
    for i in (1,2,3):
        if not all((folder(home,i,m)/(d+"_"+p+str(j)+".json")).exists()
                   for m in MODES for d in SETS for j in range(len(cases(i,d)))for p in ("exam","repeat")):continue
        old,prior,before=source(home,i)
        for m in MODES:
            root=folder(home,i,m)
            info=read(root/"check.json")
            assert info["source"]==scripts()and info["exam"]==old["exam"]and info["pack"]==old["package"]
            assert info["seed"]==i and info["mode"]==m and info["data"]==pin([cases(i,d)for d in SETS])
            assert info["isolation"]==prior[0]["identity"]["safety"]and info["atlas"]==prior[0]["identity"]["atlas"]
            for dataset in SETS:
                tasks=cases(i,dataset)
                tag=dict(seed=i,mode=m,dataset=dataset)
                details=[]
                clock=[]
                for j,t in enumerate(tasks):
                    a,b=[root/(dataset+"_"+z+str(j)+".json")for z in ("exam","repeat")]
                    x,y=read(a),read(b)
                    p=x["proof"]
                    assert p==y["proof"]and x["digest"]==y["digest"]==pin(p)
                    assert p["identity"]==info and (p["dataset"],p["index"])==(dataset,j)
                    check_refs(p,i,prior,before)
                    clock.append(dict(**tag,j=j,first=sha(a),repeat=sha(b),data=pin(p),
                                       ms=round(1000*x["seconds"]),again=round(1000*y["seconds"])))
                    for k,z in enumerate(p["turns"]):
                        details.append(dict(**tag,j=j,**evaluate(t,k,z,p["control"][k])))
                saved=root/(dataset+"_held.npz")
                assert saved==saved.resolve()
                slots["runs"].append(dict(**tag,course=pin(tasks),pack=info["pack"],count=info["count"],
                      live=info["live"],direct=old["exam"],atlas=info["atlas"],isolation=info["isolation"],
                      files=pin(scripts()),receipt=pin(details),times=pin(clock),check=sha(root/"check.json"),
                      snapshot=sha(saved)if saved.is_file()else"none"))
                slots["times"].extend(clock)
                slots["items"].extend(details)
    slots.update(public.total(slots))
    for key,data in slots.items():
        for j in range(0,len(data),256):output(f"settype_{key}_{j//256+1:03d}.csv",data[j:j+256])
    public.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
