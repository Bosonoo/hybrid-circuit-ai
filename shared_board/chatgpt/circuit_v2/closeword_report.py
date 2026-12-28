"""CLOSEWORD. Validate replays before exporting anonymous evidence."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from closeword_run import file,pin,read,code,sha,DECK
import closeword_counts as count
from report import output


def report(h):
    data=dict(runs=[],items=[])
    for i in (1,2,3):
        right=file(h,i,"repeat")
        if not right.exists():continue
        before,again=read(file(h,i,"exam")),read(right)
        s=before["proof"]
        assert s==again["proof"]and pin(s)==before["stamp"]==again["stamp"]
        assert s["code"]==code()and s["seed"]==i and s["deck"]==DECK
        data["runs"].append(dict(seed=i,deck=DECK,**s["origin"],model=s["model"],encoded=s["encoded"],
                                  exam=before["stamp"],replay=sha(right),scripts=pin(s["code"]),
                                  items=pin(s["observed"]),ms=round(before["seconds"]*1000),
                                  reverse=round(again["seconds"]*1000)))
        data["items"].extend(s["observed"])
    data.update(count.total(**data))
    for name,collection in data.items():
        for n in range(0,len(collection),448):
            output(f"closeword_{name}_{n//448+1:03d}.csv",collection[n:n+448])
    count.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
