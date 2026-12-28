"""TALKBACK. Compare completed simulated visits using the earlier BANDSTAND examiner."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from delivery_mask import mask,ready,setup,pin,PANELS
from delivery_marks import RATINGS
from bandstand_report import group
from report import output
import delivery_counts as public


def report(h):
    table={k:[]for k in public.RAW}
    for i in (1,2,3):
        if not ready(h,i):continue
        bag,extra=mask(h,i)
        m=bag[-1]
        if m["new"]:
            stamp,bits=RATINGS[i]
            values=bits.split()
            assert stamp==m["cards"]and len(values)==m["new"]
            assert all(len(v)==5 and set(v)<={"1","0"}for v in values)
        else:values=[]
        table["models"].append(dict(m,ratings=pin(values)))
        for panel in PANELS:
            block,clock,detail,marks=group(bag,panel,(*extra,values))
            table["blocks"].append(block)
            table["times"].extend(clock)
            table["items"].extend(detail)
            table["ratings"].extend(marks)
    assert table["models"]
    table.update(public.total(**table))
    for k,records in table.items():
        for j in range(0,len(records),384):
            output(f"delivery_{k}_{j//384+1:03d}.csv",records[j:j+384])
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
