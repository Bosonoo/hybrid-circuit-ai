"""Compare standalone and original policies on the earlier marked desk."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from bookstand_run import w,policy,test,COUNT,scripts


def emit():
    cases=[]
    fits=[]
    for i in (1,2,3):
        for a in policy.ACTORS:
            root=Path("v2bookstand"+a+str(i))
            path=report.DATA/root
            if not(path/"restore.json").exists():continue
            def read(k):return report.read(root/(k+".json"))
            def digest(k):return report.FILES[(root/(k+".json")).as_posix()]
            info=read("seal")
            assert info["code"]==scripts() and info["policy"]==w.digest(path/"policy.npz")
            assert info["size"]==(path/"policy.npz").stat().st_size and info["arrays"]==len(info["tiles"])
            build=read("build")
            other=read("restore")
            data=build["proof"]
            assert data==other["proof"]and data["receipt"]==digest("seal")
            assert data["policy"]==info["policy"]and data["actor"]==a and data["seed"]==i
            source=info["source"]
            assert data["width"]==source["state"]
            old=Path("v2linotyper"+a+str(i))
            deck=list(test.visits(source["eye"]["face"]))
            ref=[(j,d)for j,d in enumerate(deck)if d[2]=="ordinary"]
            assert len(ref)==len(data["panels"])==24 and test.digest([d for _,d in ref])==data["cases"]
            active=(report.DATA/old/"replay.json").exists()
            if active:
                earlier=report.read(old/"replay.json")["proof"]
                assert all(earlier[key]==v for key,v in source.items())
            rows=[]
            for j,(t,scene)in enumerate(ref):
                p=data["panels"][str(j)]
                assert p["tested"]==COUNT and p["index"]==scene[0]
                match=-1
                if active:
                    key="trial%02d"%t
                    file=old/(key+".json")
                    orig=report.read(file)
                    assert report.FILES[file.as_posix()]==earlier["trials"][key]
                    c=orig["control"]
                    match=int(w.stamp(c["draft"])==p["draft"]and c["invalid"]==p["blocked"]
                              and c["initial"]==p["prior"]and c["last"]==p["after"]and c["eye"]==p["sensor"])
                    if j==0:match*=int(orig["events"]==data["full"])
                rows.append(dict(actor=a,seed=i,case=j,trial=t,previous=match,**p))
            cases.extend(rows)
            whole=data["full"]
            fits.append(dict(actor=a,seed=i,policy=info["policy"],bytes=info["size"],total=info["amount"],
                parameters=sum(info["params"].values()),arrays=info["arrays"],tensor_digest=w.stamp(info["tiles"]),
                **info["params"],width=data["width"],matched=source["matched"],assembly=info["source"]["writer"],
                files=w.stamp(info["code"]),seal=digest("seal"),build=digest("build"),restore=digest("restore"),
                preparation=build["ready"],load=other["ready"],build_time=build["seconds"],test_time=other["seconds"],
                ticks=sum(z["tested"]for z in rows),full=whole["ticks"],written=whole["seen"],stuck=whole["stuck"],
                pending=whole["pending"],issue=whole["issue"],attempts=whole["attempts"],events=whole["events"],
                archived=int(active),same=sum(v["previous"]==1 for v in rows),pieces=sum(v["pieces"]for v in rows),
                matched_restore=int(data==other["proof"])))
    if fits:
        report.output("bookstand_fits.csv",fits)
        report.output("bookstand_replay.csv",cases)
    print("BOOKSTAND",len(fits),len(cases),"exact implementation comparisons")


if __name__=="__main__":emit()
