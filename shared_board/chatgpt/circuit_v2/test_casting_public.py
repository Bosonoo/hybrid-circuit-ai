"""Independent public checks for the nine reconstructed checkpoint fixtures."""
from pathlib import Path
import sys
from collections import defaultdict
import re
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_samewindow_public import verify,table,key,visit


def main():
    assert not sys.flags.optimize
    verify("casting")
    def pull(name):return list(table("casting",name))
    packs={}
    sizes={"barebriefbase":101,"onceballadlarge":146,"bareequalres":105}
    for r in pull("packs"):
        k=key(r)
        assert k not in packs and r["arrays"]==sizes[k[0]]
        assert 1<=k[1]<=3 and r["steps"]==768 and r["batch"]==48
        assert float(r["rate"])==.003 and float(r["clip"])==1.
        assert bool(r["original"])==bool(r["exact"])
        assert k[1]!=1 or r["exact"]
        assert (r["compared"] in (0,16))==bool(r["judged"])
        if r["judged"] and k[1]==1:assert r["compared"]==16
        for field in ("setup","proof","content","font","checkpoint","writer","lesson","runner","contact","motor","routing"):
            assert re.fullmatch(r"[a-f0-9]{64}",r[field])
        packs[k]=r
    assert all((a,1)in packs for a in sizes)
    assert len(set(r["content"]for r in packs.values()))==len(packs)
    assert len(set(r["runner"]for r in packs.values()))==1
    seen=defaultdict(list)
    for r in pull("steps"):
        assert key(r) in packs and r["step"] not in seen[key(r)]
        assert all(math.isfinite(float(r[k])) for k in ("focus","loss","norm","spelling"))
        seen[key(r)].append(r["step"])
    assert set(seen)==set(packs)
    for k,seq in seen.items():
        assert seq==sorted(seq) and seq[0]==1 and seq[-1]==packs[k]["steps"]
    for r in pull("summary"):
        p=packs[key(r)]
        if p["judged"]:assert r["replay"]==r["complete"]==1
    orig={visit(r):r for r in table("airlock","visits")}
    same=0
    for r in pull("visits"):
        k=visit(r)
        if packs[key(r)]["compared"]==16:
            if k in orig:
                assert all(r[x]==y for x,y in orig[k].items()
                           if x not in ("record","settings","save","replay"))
                same+=1
    groups=defaultdict(dict)
    for r in pull("entries"):
        d=groups[visit(r),r["site"],r["tick"]]
        assert r["case"]not in d
        d[r["case"]]=r
    for q in groups.values():
        assert set(q)==set("window phase stale cancel wrong marker delay missing".split())
        for f in ("press","move","attempt","strength","cancel","joined"):
            assert q["stale"][f]==q["delay"][f]
    print(len(packs),"actors",sum(r["judged"] for r in packs.values()),"replays graded",
          same,"prior public rows matched",len(groups),"contact groups")


if __name__=="__main__":main()
