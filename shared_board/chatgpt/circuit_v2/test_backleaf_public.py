"""BACKLEAF. Verify public counts against the story save and the original answer."""
from pathlib import Path
import argparse
from collections import defaultdict
import csv
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from backleaf_totals import counted


def read(label,prefix="backleaf"):
    def value(x):
        if re.fullmatch(r"-?[0-9]{1,8}",x):return int(x)
        if re.fullmatch(r"-?[0-9]+(?:[.][0-9]+)?(?:e[-+]?[0-9]+)?",x)and len(x)<40:return float(x)
        return x
    root=Path(__file__).resolve().parent/"metrics"
    result=[]
    for j,path in enumerate(sorted(root.glob(f"{prefix}_{label}_[0-9][0-9].csv")),1):
        assert path.name.endswith("_%02d.csv"%j)
        with path.open(encoding="utf8",newline="")as f:
            data=[{a:value(b)for a,b in z.items()}for z in csv.DictReader(f)]
        assert 0<len(data) and (len(data)<=700 or prefix=="bookroom")
        result+=data
    return result


def key(z):
    return z["arm"],z["seed"],z["panel"]


def test():
    assert not sys.flags.optimize
    t=defaultdict(list,rows=read("rows"))
    study=read("study")
    stories=read("stories")
    pages=read("pages")
    original={(key(z),z["case"]):z for z in read("visits","bookroom")}
    turns={(key(z),z["case"],z["turn"]):z for z in read("turns","bookroom")}
    bundles={(z["arm"],z["seed"]):z for z in read("bundles","bookroom")}
    assert len({key(z)for z in study})==len(study)
    assert len(stories)==4*len(study)and len(pages)==3*len(stories)
    assert len(t["rows"])==40*len(stories)
    for s in study:
        a,i,p=key(s)
        assert a in ("live","linked")and i in (1,2,3)
        assert s["policy"]==bundles[a,i]["policy"]
        assert s["ticks"]>0 and len(s["prior"])==64
        group={z["j"]:z for z in stories if key(z)==key(s)}
        assert set(group)==set(range(4))
        for j,z in group.items():
            past=original[key(s),j]
            assert z["source"]==past["receipt"]and z["snapshot"]==past["snapshot"]
            assert z["earlier"]==past["archive"]and z["matched"]
            assert z["document"]==turns[key(s),j,2]["echo"]
            data={v["mode"]:v for v in pages if key(v)==key(s)and v["j"]==j}
            assert set(data)=={"own","empty","other"}
            assert data["own"]["source"]==z["document"]
            assert data["other"]["source"]==group[j^1]["document"]
            assert not data["empty"]["section"]
            for u in data.values():
                assert u["exact"]==int(u["source"]==u["light"])
                assert (u["characters"]+255)//256==u["look"]
            block=[q for q in t["rows"]if key(q)==key(s) and q["j"]==j]
            assert len(block)==40
            for r in block:
                assert r["before"]==(z["diverted"]if r["delay"]else z["state"])
                if r["task"]in ("original","new"):
                    assert r["target"]==z["chosen"]and r["donor"]==group[j^1]["chosen"]
                if r["mode"]=="none":
                    assert not r["cost"]and r["before"]==r["stem"]
                    if not r["delay"]and r["task"]=="original":
                        earlier=turns[key(s),j,3]
                        assert r["right"]==earlier["right"]and r["n"]==earlier["n"]
                else:
                    doc=data[r["mode"]]
                    assert r["exact"]==doc["exact"]and r["cost"]==doc["section"]+2
    for a in ("live","linked"):
        for i in (1,2,3):counted(t,a,i)
    for label in ("pairs","cells","counts","ordering","decision"):
        assert t[label]==read(label),label
    print("BACKLEAF",len(study),"panels",len(t["rows"]),"branches",len(t["decision"]),"full comparisons")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--public",action="store_true",required=True)
    parser.parse_args()
    test()
