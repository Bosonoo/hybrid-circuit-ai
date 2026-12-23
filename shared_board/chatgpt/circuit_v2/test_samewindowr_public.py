"""Test that identical views with identical timing have identical behaviour."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_samewindow_public import visit,table,verify


def main():
    verify("samewindowr")
    received=defaultdict(list)
    for q in table("samewindowr","probes"):
        received[visit(q),q["form"]].append(q)
        assert q["age_ms"]==20*int(q["form"]=="late")
        for arm in ("both","age","strip","neither"):
            pre="" if arm=="both" else arm+"_"
            if q["form"]=="late":
                for k in ("cancel","press","move"):
                    assert q[pre+k]==q[arm+"_sham_"+k]
                    if arm in ("strip","neither"):
                        assert q[pre+k]==q[arm+"_steady_"+k]
            assert q[pre+"clear"]==int(q[pre+"cancel"] and q[pre+"released"]and not any(
                 q[pre+a] for a in ("move","resume","stuck","effect")))
    seen=set()
    for r in table("samewindowr","control"):
        k=visit(r),r["form"]
        assert k in received and (k,r["arm"])not in seen
        seen.add((k,r["arm"]))
        p=""if r["arm"]=="both"else r["arm"]+"_"
        assert r["n"]==len(received[k])
        for a in ("cancel","clear","legacy","effect","attempt","press","resume","move","stuck"):
            assert r[a]==sum(x[p+a]for x in received[k])
        if r["form"]=="late":
            assert r["sham_cancel"]==r["cancel"]
    assert len(seen)==len(received)*4
    path=Path(__file__).parent/"metrics"/"samewindowr_paired.csv"
    if path.exists():
        left={visit(q):q for q in table("samewindow","visits")}
        right={visit(q):q for q in table("samewindowr","visits")}
        n=0
        for row in table("samewindowr","paired"):
            k=visit(row)
            assert row["same_trace"]==(left[k]["history"]==right[k]["history"])
            for a,b in row.items():
                if a.startswith(("before_","after_")):
                    src=left if a.startswith("before_") else right
                    assert src[k][a.split("_",1)[1]]==b
            n+=1
        assert n==len(set(left)&set(right))
    print("rechecked",len(seen),"channel and stimulus comparisons")


if __name__=="__main__":
    main()
