"""Summarise prompted likelihoods separately from independently generated replies."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import math
import re
from statistics import median,mean
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from north_scores import PACKET
from north_cases import FAMILIES

TIE=.0001


def sumlog(xs):
    assert len(xs) in (1,2) and all(math.isfinite(x) and x<=1.e-7 for x in xs)
    return max(xs)+math.log(sum(math.exp(x-max(xs)) for x in xs))


def analyse(run,rows):
    assert len(rows)==512
    store={(r["task"],r["world"],r["side"]):r for r in rows}
    assert len(store)==512
    for family in FAMILIES[:8]:
        relative=[]
        individual=[]
        wrong=prior=explicit=0
        for j in range(32):
            margins=[]
            for side in (0,1):
                r=store[family,j,side]
                wrong+=r["mismatch"]
                prior+=r["earlier"]
                assert len(r["scores"])==2 and all(len(s)==1+int(family in ("count","transfer")) for s in r["scores"])
                a,b=[sumlog(s) for s in r["scores"]]
                margins.append((a-b)*(1 if side==0 else -1))
            individual.extend(margins)
            explicit+=min(margins)>TIE
            relative.append(sum(margins))
        sensitivity=sum(x>TIE for x in relative)
        yield dict(run=run,task=family,pairs=32,positive=sensitivity,negative=sum(x< -TIE for x in relative),
                   both=explicit,individual=sum(x>TIE for x in individual),mean=mean(relative),
                   median=median(relative),median_absolute=median(abs(x) for x in relative),
                   earlier_invalid=prior,first_mismatch=wrong,criterion=not wrong and not prior
                   and sensitivity>=24 and explicit>=16)


def emit():
    rows=[]
    for p in sorted(report.DATA.glob("v2workspace*/prob_*.json")):
        name=p.stem.removeprefix("prob_")
        assert re.fullmatch("[a-z]+(?:base|wide|large)[123]",name)
        parent=p.with_name("north_"+name+".json")
        obj=report.read(p.relative_to(report.DATA))
        assert obj["source"]==sha256(parent.read_bytes()).hexdigest()
        first=report.read(parent.relative_to(report.DATA))
        assert first["packet"]==obj["packet"]==PACKET and first["weights"]==obj["weights"]
        assert obj["run"]==name and obj["seconds"]>0
        rows.extend(dict(r,seconds=obj["seconds"],weights=obj["weights"]) for r in analyse(name,obj["rows"]))
    if rows:
        report.output("books_north_likelihood.csv",rows)
        print("checked",len(rows),"likelihood panels")


if __name__=="__main__":
    emit()
