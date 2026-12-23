"""READERSHIP. Publish numerical ratings only after all six sheets are locked."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import readership as r
import report


def emit():
    allrows={key:[]for key in ("rows","summary","decision")}
    root=report.DATA.resolve()
    def get(p):return report.read(p.relative_to(root))
    for i in (1,2,3):
        p=r.folder(root,i)/"result.json"
        if p.exists():
            z=r.results(root,i,get)
            assert get(p)==z
            for k,v in z.items():allrows[k].extend(v)
    for k,v in allrows.items():
        if v:report.output("readership_"+k+".csv",v)
    print("READERSHIP",len(allrows["rows"]),"locked readings")


if __name__=="__main__":emit()
