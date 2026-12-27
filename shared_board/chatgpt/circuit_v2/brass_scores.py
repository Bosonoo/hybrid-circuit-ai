"""Verify two independent BRASS passes. Export packed Boolean results and digests."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_brass_public import ARMS,GROUPS,stamp,grade
from brass import assert_controls,fixtures,pins,code,w,split
import report


def emit(src,out):
    split(src,out)
    rows=defaultdict(list)
    for i in (1,2,3):
        d=out/f"v2brass{i}"
        if not (d/"repeat.json").is_file():continue
        x,y=[w.read(d/(p+".json")) for p in ("exam","repeat")]
        z=x["proof"]
        root,refs=pins(src,out,i)
        assert z==y["proof"] and z["seed"]==i and z["scripts"]==code()
        assert z["anchors"]==refs and z["delivery"]==stamp(w.read(root/"return.json"))
        assert set(z["tests"])==set(ARMS) and set(z["norms"])==set(GROUPS)
        assert_controls(z["tests"],refs)
        assert x["seconds"]<=7200 and y["seconds"]<=7200
        pin=fixtures(src,i)[-1]
        rows["runs"].append(dict(seed=i,paired=1,initial=refs["open"]["writer"],endpoint=refs["combined"]["writer"],
             scripts=stamp(z["scripts"]),experiment=stamp(z),deck=pin,delivery=z["delivery"],
             seconds=x["seconds"]+y["seconds"],degrees=max(x["degrees"],y["degrees"]),peak=max(x["peak"],y["peak"]),
             exam=w.digest(d/"exam.json"),repeat=w.digest(d/"repeat.json")))
        for key in GROUPS:
            r=z["norms"][key]
            assert r["part"]==key
            rows["scales"].append(dict(seed=i,**r))
        for a in ARMS:
            result=z["tests"][a]
            assert result["tasks"]["prompts"]==pin
            items=result["routes"]
            assert all(r["variation"]==a and r["seed"]==i for r in (result["tasks"],*items))
            rows["tasks"].append(result["tasks"])
            rows["routes"]+=items
    assert rows["runs"]
    rows.update(grade(rows))
    for k,v in rows.items():
        report.output("brass_"+k+"_001.csv",v)
    for r in rows["summary"]:
        print(*(r[k] for k in ("seed","variation","original","short","long","ordinary","unwanted","lead","full")))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(*map(Path,sys.argv[1:3]))
