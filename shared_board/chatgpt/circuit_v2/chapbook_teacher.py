"""Teacher-only positive and reuse controls. No model calls or scores."""
from pathlib import Path
import random
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chapbook_grade as gr
import chapbook_fiction as c
import report


def reply(t):return dict(text=t,ids=[8],blocked=0,reason="end")


def examine(i,info):
    views=gr.views(i,info["stories"],info["extra"])
    table=Counter()
    for j in range(10):
        for d in range(4):
            z,q=c.scenario("common",j,d)
            a=c.write(26731+j,z,j)
            supplied=dict(name=z["hero"],keep=c.TERMS[j],math="five",edit="Jean")
            answers={k:reply(v)for k,v in supplied.items()}
            def trial(z,v=a,r=answers,ref=views):
                return gr.grade(z,q,reply(v),r,"Jean",ref)
            data=trial(z)
            assert data["pair"] and data["effect"] and data["callback"] and data["structure"]
            # Positive independent of practice-overlap gate, then exact
            # repetitions, swapped settings and the wrong spoken answer.
            assert trial(z,ref=(set(),set()))["whole"]
            assert not trial(z,a+" "+a)["whole"]
            assert not trial(z,r={**answers,"keep":reply(c.TERMS[j+1])})["whole"]
            for xor in (1,3):
                wrong=c.scenario("common",j,d^xor)[0]
                assert not trial(wrong)["pair"]
            for key in ("actor","tool","pair","effect","distinct","callback","structure","clean",
                        "written","whole","lines","copied","repeated20"):
                table[key]+=data[key]
    return dict(seed=i,examples=40,known_lines=len(views[0]),known_grams=len(views[1]),**table)


def emit():
    scores=[]
    for i in (1,2,3):
        info=report.read(Path("v2chapbook"+str(i))/"deck.json")
        scores.append(examine(i,info))
    report.output("chapbook_teacher.csv",scores)
    print("CHAPBOOK known",[(x["seed"],x["whole"],x["lines"],x["copied"])for x in scores])


if __name__=="__main__":emit()
