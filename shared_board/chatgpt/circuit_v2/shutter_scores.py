"""Recount the two menu sensor rules at identical choice levels."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from doorway_scores import examine,scan,exists,decision,digest,FAMILIES,KINDS,PANEL
from shutter_run import settings,MAP_BYTES


def comparison(a,b):
    assert len(a)==len(b)
    valid=bad=0
    for x,y in zip(a,b,strict=True):
        assert all(x[k]==y[k] for k in ("image","group","intent","choice","argmax","write","reply","rest"))
        assert y["map_replay"]==(10 if y["hidden"] and y["ticks"]>=15 else 0)
        if x["closed"]==4:
            assert y["old_loss"] in ("marker","letter","pointer")
        else:
            assert y["old_loss"]=="other" and not y["clean_visible"]
        if y["intent"]<2 and y["right"]:
            valid+=1
            bad+=1-y["success"]
    return dict(closed4=sum(r["closed"]==4 for r in a),
          markers=sum(r["old_loss"]=="marker" for r in b),
          letters=sum(r["old_loss"]=="letter" for r in b),
          pointer=sum(r["old_loss"]=="pointer" for r in b),
          visible=sum(r["clean_visible"] for r in b),valid=valid,missed=bad,
          old_missed=sum(1-r["success"] for r in a if r["intent"]<2 and r["right"]),
          rescued=sum(y["success"] and not x["success"] for x,y in zip(a,b)),
          lost=sum(x["success"] and not y["success"] for x,y in zip(a,b)),
          new_bad=sum(y["bad_press"] and not x["bad_press"] for x,y in zip(a,b)),
          removed_bad=sum(x["bad_press"] and not y["bad_press"] for x,y in zip(a,b)),
          old_bad=sum(x["bad_press"] for x in a),new_total=sum(y["bad_press"] for y in b),
          map_checks=sum(y["map_replay"]==10 for y in b))


def emit():
    t=defaultdict(list)
    baseline=defaultdict(list)
    for a in FAMILIES:
        for i in (1,2,3):
            if not any(exists(Path("v2shutter"+k+a+str(i))/"settings.json") for k in KINDS):
                continue
            arms=examine(baseline,a,i)
            assert arms
            for k in KINDS:
                src=Path("v2doorway"+k+a+str(i))
                dest=Path("v2shutter"+k+a+str(i))
                if not exists(dest/"settings.json"):
                    continue
                cfg=report.read(dest/"settings.json")
                assert cfg==settings(a,i,k,arms[k]) and report.read(src/"settings.json")==cfg["base"]
                head=dict(family=a,seed=i,contact=k)
                old={}
                new={}
                changes={}
                for view in PANEL:
                    p=view+".json"
                    if not exists(dest/p):
                        continue
                    assert report.read(dest/p)["previous"]==digest(report.DATA/src/p)
                    before=scan(baseline,src,cfg["base"],head,view)
                    after=scan(t,dest,cfg,head,view)
                    old[view],new[view]=before,after
                    diff=comparison(before[1],after[1])
                    changes[view]=diff
                    t["matched"].append(dict(**head,view=view,**diff,byte_map=MAP_BYTES,
                        before=before[0]["right"],after=after[0]["right"],**cfg["source"]))
                if len(changes)!=len(PANEL):
                    continue
                pair=[changes[k] for k in ("natural","mirror")]
                prev,post=decision(old),decision(new)
                assert all(q["valid"] for q in pair)
                total=lambda k:sum(p[k] for p in pair)
                extra=sum(q["new_bad"] for q in changes.values())
                conditional=all(p["missed"]*100<=2*p["valid"] and p["missed"]<p["old_missed"] for p in pair)
                causes=int(total("closed4")>0 and 10*total("visible")>=9*total("closed4"))
                t["decision"].append(dict(**head,ordinary=prev["primary"],after=post["primary"],
                     rotated=prev["rotated"],after_rotated=post["rotated"],
                     obstruction=total("closed4"),prior_visible=total("visible"),diagnosis=causes,
                     before=total("old_missed"),remaining=total("missed"),eligible=total("valid"),
                     new_wrong=extra,conditional=int(conditional),gate=int(conditional and not extra),
                     adopted=int(conditional and not extra and post["passed"])))
    for name,rows in t.items():
        if rows:
            report.output("shutter_"+name+".csv",rows)
    print("SHUTTER",len(t["panels"]),"panels",len(t["decision"]),"complete")


if __name__=="__main__":
    emit()
