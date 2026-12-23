"""Teacher-only positive and reuse controls. No model calls or scores."""
from pathlib import Path
import random
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marbling_grade as gr
import marbling_fiction as c
import report


def reply(t):return dict(text=t,ids=[8],blocked=0,reason="end")


def examine(i,info):
    views=gr.views(i,info["stories"])
    table=Counter()
    for t in range(12):
        for d in range(4):
            z,q=c.scenario("common",t,d)
            a,spans=c.write(random.Random(t*4+d),z,0,t)
            answers=dict(name=c.PENS[0],keep=c.TERMS[t],math="five",edit="Jean")
            data=gr.grade(z,q,reply(a),{k:reply(v)for k,v in answers.items()},"Jean",views)
            for k in ("actor","job","tool","signal","action","one","callback","recall",
                      "structure","clean","whole","lines","copied","repeated20"):
                table[k]+=data[k]
    return dict(seed=i,examples=48,known_lines=len(views[0]),known_grams=len(views[1]),**table)


def emit():
    scores=[]
    for i in (1,2,3):
        info=report.read(Path("v2marbling"+str(i))/"deck.json")
        scores.append(examine(i,info))
    report.output("marbling_teacher.csv",scores)
    print("practice-control",[(s["seed"],s["whole"],s["copied"],s["lines"])for s in scores])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit()
