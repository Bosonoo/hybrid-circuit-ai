"""Join TILTSPLIT to the TILTCUT family of printed exhibits."""
from fractions import Fraction as F
from pathlib import Path
import argparse
import json
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import tiltpair_exhibits as prior
import tiltcut_exhibits as base


def collect():
    tab=prior.collect()
    data=base.rows("split")
    old={r["grid"]:r for r in base.rows("pair")}
    assert [r["grid"] for r in data]==list("ABCDEFGHIJKLMNOPQ")
    checks=[]
    for r in data:
        tag=r["grid"]
        if tag in old:
            for i,j in (("boxes","rectangles"),("cuts","cuts"),("assignments","assignments")):
                assert r[i]==old[tag][j]
        assert r["boxes"]+r["positive"]==r["cuts"]
        assert 0<=r["block_gain"]<=r["positive"]
        if r["sites"]<4:
            assert not r["block_gain"]
        w=F(r["max_w_num"],r["max_w_den"])
        # A cut of an additive score cannot reject both complementary
        # recombinations of one given ordered pair. Coincident draws pass.
        assert F(r["max_gap_lo_ppm"],10**6)<=w<F(1,2)
        assert (not w)==(not r["positive"])
        fmt=base.fmt
        checks.append([tag,*[fmt(r[k]) for k in
                        ("cuts","positive","block_gain","direct")],str(w),
                        base.lower(r,"max_gap_")])
    tab["split"]=checks
    return tab


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",type=Path)
    args=parser.parse_args()
    result=collect()
    if args.check:
        figs=json.loads(args.check.read_bytes())
        tables={k:v["data"] for k,v in figs.items() if "heads" in v}
        assert tables==result and figs["shellratio"]["rows"]==result["single"]
        print(len(result),"tables and normalized series match source measurements")
    else:
        print(json.dumps(result))
