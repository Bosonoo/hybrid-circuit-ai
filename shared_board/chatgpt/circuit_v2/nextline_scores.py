"""NEXTLINE. Descriptive comparisons only. The original registrations stand."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import nextline as study
import report

def emit():
    cases=list(study.all_rows(report.DATA))
    sums=study.summarize(cases)
    for label,data in (("items",cases),("groups",sums)):
        for j in range(0,len(data),800):
            report.output("nextline_"+label+"_%02d.csv"%(1+j//800),data[j:j+800])
    print("NEXTLINE",len(cases),len(sums),study.signature(cases),study.signature(sums))

if __name__=="__main__":
    emit()
