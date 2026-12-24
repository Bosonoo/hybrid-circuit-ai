"""FULLSTOP. Paired examiner counts from redacted records only."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

PROBES=("original_full","second_full","brief_full","short_full","hero_full","sum_full",
        "original_forecast","original_inner","original_role")


def measure(items):
    forms=defaultdict(dict)
    for row in items:
        key=(row["seed"],row["arm"])
        trial=(row["d"],row["j"],row["probe"])
        assert trial not in forms[key]
        forms[key][trial]=row
    panels=[]
    for (seed,a),records in sorted(forms.items()):
        assert seed in (1,2,3)and a in ("normal","forward") and len(records)==48*len(PROBES)
        for p in PROBES:
            pairs=[(records[d,j,"original_full"],records[d,j,p])for d in range(4)for j in range(12)]
            for old,row in pairs:
                assert row["story"]==old["story"] and row["ended"]==old["ended"]
                assert not row["exact"]or row["stop"]
                assert row["start"]<=row["mentions"]and row["echo"]<=row["start"]
                assert row["start"]<=row["available"]
                assert not row["exact"]or p=="sum_full"or (row["start"]and row["ended"])
                if p.startswith("original"):assert old["prepared"]==row["prepared"]
            panel=dict(seed=seed,arm=a,probe=p,n=len(pairs))
            for k in ("available","ended","start","mentions","echo","exact","stop","other",
                      "words","pieces","blocked","just","follows"):
                panel[k]=sum(row[k]for old,row in pairs)
            panel["repairs"]=sum(r["exact"]and not z["exact"]for z,r in pairs)
            panel["spoils"]=sum(z["exact"]and not r["exact"]for z,r in pairs)
            panel["repaired_starts"]=sum(z["start"]and not z["exact"]and r["exact"]for z,r in pairs)
            panel["lost_starts"]=sum(z["start"]and not r["start"]for z,r in pairs)
            panel["changed"]=sum(z["reply"]!=r["reply"]for z,r in pairs)
            panel["comparable"]=int(p!="sum_full")
            if not panel["comparable"]:
                for k in ("repairs","spoils","repaired_starts","lost_starts"):panel[k]=-1
            assert panel["exact"]<=panel["stop"]<=48
            panels.append(panel)
    return panels


def check():
    items=list(table("fullstop","items"))
    panels=list(table("fullstop","panels"))
    assert items and panels==measure(items)
    ref={(x["seed"],x["arm"],x["d"],x["j"]):x for x in table("heroname","items")if x["form"]=="return"}
    results=list(table("fullstop","runs"))
    assert len(results)*len(PROBES)==len(panels)
    for row in items:
        if row["probe"]!="original_full":continue
        z=ref[row["seed"],row["arm"],row["d"],row["j"]]
        assert z["fingerprint"]==row["story"]and z["name"]==row["exact"]
        assert z["names"]==row["reply"] and z["mentioned"]==row["mentions"]
        assert row["start"]==int(z["chosen"]==z["lead"]and z["chosen"]!=0)
    print("FULLSTOP",len(results),len(panels),len(items))


if __name__=="__main__":check()
