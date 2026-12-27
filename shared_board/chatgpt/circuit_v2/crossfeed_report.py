"""Recompute original and cyclic comparison scores from both counterfactual replays."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossfeed_run as run
import crossfeed_counts as scores
from crossfeed_run import read,sha,wire,study
from brocade_report import answer
from patchwork_counts import g
from storyfork_counts import verdict,analyse,deck,PANELS
from loom_counts import rows
from loom_scores import export


def examine(home,i,data):
    d=run.place(home,i)
    old,reference=run.prior(home,i)
    x,y=(read(d/f"{k}.json")for k in ("exam","repeat"))
    z=x["proof"]
    assert z["key"]==reference and z==y["proof"]and wire.stamp(z)==x["hash"]==y["hash"]
    assert scores.MODES==run.MODES
    ref=g.reference(i)
    lex=study.ctl.Lexicon(home,i)
    code=deck(i)
    ordinary={(r["panel"],r["j"],r["alternative"]):r["prior"]for r in rows("trials","distaff")
              if r["seed"]==i and r["arm"]=="held"}
    assert len(ordinary)==432
    for j,entry in enumerate(code):
        key=str(j-j%12)
        def decode(record):return answer(record,j%12,lex,study.LIMIT)
        intro=decode(old["panels"]["familiar"][key]["before"][0])
        for mode in run.MODES:
            sample=z["trial"][key][mode]
            if mode in ("normal","sham"):assert sample==old["probes"][key]
            cancelled=decode(sample["no"])
            for p in PANELS:
                for k in range(3):
                    current,after=sample["free"][p][str(k)]
                    start=old["probes"][key]["free"][p][str(k)][0]
                    run.verify_change(start,current,mode)
                    tale=decode(current)
                    row=verdict(i,"held",p,j,k,intro,tale,decode(after),cancelled,ordinary[p,j,k],ref)
                    other=analyse(tale[0],entry[1],(k+1)%3,tale[2],ref)
                    data["items"].append(dict(**row,mode=mode,donor=other["exact"],donor_whole=other["whole"]))
    data["runs"].append(dict(**reference,stamp=x["hash"],repeat=sha(d/"repeat.json"),
                    elapsed_ms=round(1000*x["seconds"]),reverse_ms=round(1000*y["seconds"]),
                    thermal=max(x["thermal"],y["thermal"]),peak=max(x["peak"],y["peak"]),ticks=z["ticks"]))


def grade(home):
    data=defaultdict(list)
    for i in (1,2,3):
        if (run.place(home,i)/"repeat.json").exists():examine(home,i,data)
    data.update(scores.recalculate(data))
    export(data,"crossfeed")
    scores.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    grade(Path(sys.argv[1]))
