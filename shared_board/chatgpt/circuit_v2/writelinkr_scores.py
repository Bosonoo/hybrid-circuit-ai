"""Record signed evidence, frozen author tests and matched original cases."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import writelink_scores as parent
import writelinkr_totals as score
from writelink_scores import ROOT,Tokenizer,report,fits,run,g,read


def study(t,i,tok):
    home=ROOT/f"v2writelinkr{i}"
    trained=fits(t,i,home)
    if not trained:return
    before=defaultdict(list)
    parent.study(before,i,tok)
    practice=g.views(i,read(ROOT/f"v2foreshadow{i}/deck.json")["stories"])
    mask=read(ROOT/f"v2seafoldcourse{i}/queries.json")["legal"]
    for a in trained:
        if a!="linked"and (home/a/"replay.json").is_file():
            run(t,i,a,home,tok,mask,practice)
    score.matched(t,before,i)


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):study(t,i,tok)
    for label,rows in t.items():
        for j in range(0,len(rows),600):
            report.output(f"writelinkr_{label}_{j//600+1:02d}.csv",rows[j:j+600])
    print("WRITELINKR",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
