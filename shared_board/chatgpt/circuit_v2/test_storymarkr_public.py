"""Verify original and new questions and paired changes independently."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storymarkr_totals import branches,compare
from test_propername_public import table
from test_storymark_public import check as parent


def source(k):
    return list(table("storymarkr",k))


def check():
    parent(source)
    t=defaultdict(list)
    for k in ("queries","fresh","legacy","fits","visits"):t[k]=source(k)
    old={(v["seed"],v["arm"]):v for v in table("storymark","fits")}
    for v in t["fits"]:
        i,a=v["seed"],v["arm"]
        prior=old[i,a]
        for k in ("before","sampling","batch","steps","rate","n","shuffled","lines","vocab"):
            assert v[k]==prior[k]
        assert v["held"]=="1ad3ae980691208a31186079104edfdfef336513381b326ecfde8bc712915bcc"
        branches(t,i,a)
    compare(t,list(table("storymark","visits")))
    for k in ("detail","selection","factors","subjects","requests","paired"):
        assert t[k]==source(k),k
    print("STORYMARKR",len(t["fits"]),"fits",len(t["paired"]),"changes checked")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()
