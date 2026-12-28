"""CAUSEWAY. Keep raw exam histories private. Require exact replay before counting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from causeway_counts import verify,ARMS,FIELDS,pin,total,select,INFO,SAFE,w
from causeway_run import place,sha,read,code
from report import output


def report(home):
    tabs={k:[]for k in FIELDS}
    for i in (1,2,3):
        for f in w.FAMILIES:
            d=place(home,i,f)
            exam=read(d/"exam.json")
            rev=read(d/"repeat.json")
            z=exam["proof"];cfg=z["cfg"]
            assert z==rev["proof"]and exam["stamp"]==rev["stamp"]==pin(z)
            assert (i,f,cfg["scripts"])==(cfg["seed"],cfg["family"],code())
            assert set(z["results"])==set(ARMS)
            times={}
            for a in ARMS:
                times["exam_"+a]=round(exam["cost"][a]*1000)
                times["repeat_"+a]=round(rev["cost"][a]*1000)
                for deck,depths in (("past",w.DEPTHS),("further",w.CHALLENGE)):
                    for n,p in zip(depths,z["results"][a][deck],strict=True):
                        header=dict(seed=i,family=f,arm=a,deck=deck,depth=n)
                        for src,dst,fields in (("records","items",INFO),("safety","safety",SAFE)):
                            assert all(r["depth"]==n for r in p[src])
                            tabs[dst].extend(dict(**header,**select(r,fields))for r in p[src])
            tabs["runs"].append(dict(seed=i,family=f,ref=cfg["ref"],reader=cfg["reader"],model=cfg["model"],
                deck=cfg["deck"],code=pin(cfg["scripts"]),receipt=exam["stamp"],exam=sha(d/"exam.json"),
                repeat=sha(d/"repeat.json"),ms=round(1000*exam["seconds"]),again=round(1000*rev["seconds"]),**times))
    tabs.update(total(**tabs))
    for k,data in tabs.items():
        for n in range(0,len(data),384):output(f"causeway_{k}_{n//384+1:03d}.csv",data[n:n+384])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
