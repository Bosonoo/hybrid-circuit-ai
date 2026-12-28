"""COUNTERPOINT. Unmask only after recording an entire start's blind readings."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import counterpoint_counts as count
from counterpoint_mask import pin,masked
from report import output


def report(h):
    table=dict(runs=[],items=[])
    for i in sorted(count.marks.REVIEWS):
        cards,sample,runs=masked(h,i)
        key,review=count.marks.read(i)
        assert pin(cards)==key and len(review)==len(cards)
        table["items"].extend(sample)
        for run in runs:
            receipt=pin([s for s in sample if s["arm"]==run["arm"]])
            table["runs"].append(dict(**run,blind=key,cards=len(cards),items=receipt))
    table.update(count.total(**table))
    for name,data in table.items():
        for j in range(0,len(data),384):
            output(f"counterpoint_{name}_{j//384+1:03d}.csv",data[j:j+384])
    count.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
