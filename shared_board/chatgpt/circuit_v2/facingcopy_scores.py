"""FACINGCOPY. Publish numerical ratings only after all ten sheets are locked."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import facingcopy as r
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
        if v:report.output("facingcopy_"+k+".csv",v)
    print("FACINGCOPY",len(allrows["rows"]),"locked readings")


if __name__=="__main__":emit()
