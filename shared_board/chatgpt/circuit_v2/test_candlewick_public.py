"""Audit the public numerical CANDLEWICK record without the private writers."""
from pathlib import Path
from collections import Counter
import argparse
import csv
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import candlewick_totals as t
import test_foreshadow_public as earlier


def rows(k):
    def parse(s):
        if re.fullmatch("-?[0-9]{1,9}",s):return int(s)
        if re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?(?:e[-+][0-9]+)?",s):return float(s)
        return s
    out=[]
    for j,p in enumerate(sorted(earlier.ROOT.glob("candlewick_"+k+"_[0-9][0-9].csv")),1):
        assert p.name.endswith("_%02d.csv"%j)
        with p.open(encoding="utf8",newline="")as f:
            data=[{k:parse(v)for k,v in z.items()}for z in csv.DictReader(f)]
            assert 0<len(data)<=(4000 if k=="positions"else 600)
            out.extend(data)
    return out


def key(z):return z["seed"],z["arm"],z["form"],z["j"],z["change"]


def main():
    proof=rows("proofs")
    cases=rows("stories")
    probes=rows("positions")
    assert len(proof)>0 and len(proof)*288==len(cases)==len(probes)//27
    assert len(probes)==27*len(cases)
    assert len({(v["seed"],v["arm"])for v in proof})==len(proof)
    prior={key(v):v for v in earlier.load("items")}
    history={key(v):v for v in cases}
    assert len(history)==len(cases)
    counts=Counter()
    starts={(key(z),z["slot"]):z for z in probes if z["mark"]=="first"}
    assert len(starts)==len(history)*3
    for r in probes:
        k=key(r)
        c=history[k]
        b=prior[k]
        u=t.ROLES.index(r["slot"])
        marker=r["mark"]
        assert r["index"]==c["at_"+marker] and c["length"]==r["pieces"]==b["tokens"]
        assert c["digest"]==b["fingerprint"] and c["ended"]==b["ended"]
        assert (r["truth"],r["item"])==(b["occupation"] if u==0 else b["instrument"],b["instrument"])
        assert r["ask"]==b["answer_"+t.DIRECT[u]]
        assert (r["original"]==r["truth"])==b[("forecast_job","forecast_item","forecast_effect")[u]]
        assert all(r[v]==starts[(k,r["slot"])][v]for v in ("initial_p","echo","original","said","first_item"))
        counts[k,r["slot"],marker]+=1
    assert max(counts.values())==1 and len(counts)==len(probes)
    panels=t.tables(probes)
    assert panels==rows("panels") and t.leads(panels)==rows("leads")
    assert len(panels)==len(proof)*81
    print("CANDLEWICK",len(cases),"verified stories and",len(probes),"prefix checks",
          sum(r["decline"]for r in rows("leads")),"declines")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--public",action="store_true",required=True)
    cli.parse_args()
    main()
