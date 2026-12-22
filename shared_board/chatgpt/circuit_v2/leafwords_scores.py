from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import leafwords as m
import report


def emit():
    h=report.DATA
    by=[]
    totals=[]
    for i in (1,2,3):
        for a in m.PARENTS:
            if (h/("v2flyleaf"+a+str(i))/"restart.json").is_file():
                x,s=m.analyse(h,a,i,lambda p:report.read(p.relative_to(h)))
                by.extend(v["score"] for v in x)
                totals.extend(s)
    if by:
        report.output("leafwords_cases.csv",by)
        report.output("leafwords_summary.csv",totals)
    print("LEAFWORDS",len(by),len(totals))


if __name__=="__main__":
    emit()
