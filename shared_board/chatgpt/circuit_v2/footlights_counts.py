"""FOOTLIGHTS. Check every published contact equivalence, probe and held choice."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from footlights_cases import deck,pin,PANELS
from batonr_cases import ARMS


def scores(runs,signals,items):
    reference=buckets(rows("fits","batonr"),"seed","arm")
    sense=buckets(signals,"seed")
    checked=buckets(items,"seed","arm")
    data=deck()
    assert len(runs)==len(checked)==12 and len(sense)==3
    assert len({u["program"]for u in runs})==1
    out=[]
    for entry in runs:
        i,a=entry["seed"],entry["arm"]
        assert a in ARMS and entry["deck"]==pin(data)and entry["replayed"]<200000
        assert all(entry[k]==reference[i,a][0][k]for k in ("model","surface"))
        signals=sense[i,]
        values=checked[i,a]
        assert entry["signals"]==pin(signals)and entry["items"]==pin(values)
        storage=[]
        for j,(u,v)in enumerate(zip(signals,values,strict=True)):
            assert u["idx"]==v["idx"]==j and u["case"]==v["case"]==pin(data[j])
            assert u["n"]==v["size"] and v["hit"]==v["desired"]*v["majority"]
            assert v["desired"]==int(v["top"]in data[j]["sites"])and v["reject"]==int(v["top"]in data[j]["rival"])
            if j%2:continue
            s,t=signals[j+1],values[j+1]
            collision=u["original"]==s["original"]
            assert u["spell"]==s["spell"]and u["n"]==s["n"]
            success=v["hit"]*t["hit"]
            if collision:
                assert v["top"]==t["top"]and v["delta"]<200000 and not success
            storage.append(dict(panel=v["panel"],j=v["j"],blind=int(collision),original=int(u["pieces"]==s["pieces"]),
                  enhanced=int(collision and u["extra"]==s["extra"]),same=int(v["top"]==t["top"]),
                  individual=v["hit"]+t["hit"],pair=success))
        assert len(storage)==288
        for p in PANELS:
            small=[v for v in storage if v["panel"]==p]
            groups=buckets(small,"j")
            assert len(groups)==48 and len(small)==96
            out.append(dict(seed=i,arm=a,panel=p,pairs=len(small),
                **{k:sum(v[k]for v in small)for k in ("blind","original","enhanced","same","individual","pair")},
                complete=sum(rows[0]["pair"]*rows[1]["pair"]for rows in groups.values())))
    return dict(summary=out)


def check():
    t=scores(*(list(rows(k,"footlights"))for k in ("runs","signals","items")))
    assert t["summary"]==list(rows("summary","footlights"))
    for r in t["summary"]:
        if r["arm"]=="rc_mix":print(*r.values())


if __name__=="__main__":check()
