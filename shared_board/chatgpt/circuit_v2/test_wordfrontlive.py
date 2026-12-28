"""Exercise the original FOUNDRY endpoints before allocating an author run."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordfrontlive_report as report
from wordfrontlive_report import (ARM,ENDPOINT,rows,confirm,Lexicon,prompt,pin,LIMIT,audit,STAMP)


def test(h,i):
    assert LIMIT==128 and audit()==STAMP
    base={(r["seed"],r["panel"],r["stop"],r["j"]):r for r in rows("items","wordfront")}
    _,old=confirm(h,"longkeel",i,ARM)
    test=[]
    for b in range(4,8):
        q=old["data"][str(b)]
        cases=[]
        for p,k in ENDPOINT.items():
            for stop in (0,1):
                tag="quiet"if stop else k
                lines=[prompt(j,p,stop)for j in range(12*b,12*b+12)]
                # Exercise the cancellation branch with a known old withdrawal record.
                # Only the unchanged positives are used for parity. No new credit.
                cases.append(dict(panel=p,stop=stop,data=q["cases"][tag],prompt=pin(lines)))
        test.append(dict(opening=q["opening"],anchor=q["before"],tests=cases))
    with patch.object(report,"PANELS",tuple(ENDPOINT)):
        scored=list(report.checked(i,test,old,Lexicon(h,i),base))
    idx={(r["j"],r["panel"]):r for r in rows("items","longkeel")if r["seed"]==i and r["arm"]==ARM}
    for x in scored:
        if x["stop"]:continue
        y=idx[x["j"],ENDPOINT[x["panel"]]]
        for k in ("prompt","response","attempt","post","strict","later","whole","bad","raw","internal","active"):
            assert x[k]==y[k]
    assert len(scored)==192
    print("WORDFRONTLIVE",i,"96 prior positives match, 96 withdrawal fixtures decoded")


if __name__=="__main__":test(Path(sys.argv[1]),int(sys.argv[2]))
