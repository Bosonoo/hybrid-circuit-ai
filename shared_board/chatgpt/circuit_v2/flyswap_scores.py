"""FLYSWAP. Read only completed and independently verified evidence."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyswap_run as r
from test_flyswap_public import group
import report


def collect():
    t=defaultdict(list)
    for s,deck in r.c.pools()[1].items():
        index=0
        for plans in deck:
            for events in plans:
                t["events"].append(dict(schedule=s,j=index,pairs="p"+"_".join(map(str,events))))
                index+=1
    for i in (1,2,3):
        for a in r.cell.ARMS:
            path=r.site(Path(),i,a)
            if not (report.DATA/path/"replay.json").exists():continue
            f,g=[report.read(path/(z+".json")) for z in ("fit","replay")]
            v=f["proof"]
            assert v==g["proof"] and v["scripts"]==r.codes()
            assert v["arm"]==a and v["seed"]==i
            for k,fn in (("middle","step100.pt"),("last","final.pt")):
                assert r.seal((report.DATA/path/fn).read_bytes())==v[k]
            assert r.seal(bytes.fromhex("".join(q["data"] for q in f["trajectory"])))==v["course"]
            assert f["trajectory"][-1]["end"]==v["endpoint"]
            for z in f["trajectory"]:t["steps"].append(dict(seed=i,arm=a,**z))
            macs={"slots":6*(9*16+16*3),"gru5":315,"gru49":3*49*65+6*49}.get(
                        a,18*(9*16+16*3)+30*(7*12+12*3)+2*18*30)
            t["fits"].append(dict(**{k:v[k] for k in ("arm","seed","width","n","course","version","resumed",
                    "last","middle","first","endpoint")},macs=macs,training=f["training"],total=f["seconds"],again=g["seconds"],
                exam=report.FILES[(path/"fit.json").as_posix()],replay=report.FILES[(path/"replay.json").as_posix()],
                source=r.seal(r.json.dumps(v["scripts"],sort_keys=True).encode())))
            for panel,trial in v["trials"].items():
                x,y,e=r.c.panel(panel)
                assert trial["tag"]==r.seal(x,y) and trial["ticks"]==len(x)
                for mode,q in trial["arms"].items():
                    assert len(q["through"])==len(e)
                    t["predictions"].append(dict(seed=i,arm=a,schedule=panel,mode=mode,
                        data=trial["tag"],ticks=trial["ticks"],trace=trial["state"],logits=q["hash"],gap=q["gap"],
                        tied=q["tied"],loss=q["loss"],answers="".join("abcdefx"[j] for j in q["decisions"]),
                        prefixes="n"+"_".join(map(str,q["through"]))))
    group(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),1100):
            report.output("flyswap_%s_%03d.csv"%(k,j//1100+1),rows[j:j+1100])
    print("FLYSWAP",len(t["fits"]),t["decisions"])


if __name__=="__main__":emit()
