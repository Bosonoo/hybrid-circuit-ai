"""Constructed mechanical scoring controls. None involves a trained author's output."""
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
from foreshadow_grade import c,cases,action,grade,cue,quiet
import report


def run():
    tok=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    practice=(set(),set(),set())
    examples=0
    rng=random.Random(54712)
    def trial(s,ref,end=True):
        ids=[x+8 for x in tok.encode(s).ids]
        assert tok.decode([v-8 for v in ids])==s
        return action(tok,ref,dict(ids=ids,text=s,blocked=0,reason="end"if end else "limit"),practice)
    for f in cases.MODES:
        for j in range(24):
            for d in range(4):
                ref=cases.scene(f,j,d)
                alt=cases.scene(f,j,d^1)
                assert ref["job"]==alt["rival"] and alt["tool"]==ref["other"]
                s=cases.tale(rng,ref,"Terry")
                q=trial(s,ref)
                # A synthetic teacher should pass the primary measure.
                assert q["event"]==q["ordered"]==q["rigorous"]==1,(j,d,q)
                assert not trial(s,alt)["event"] and not trial(s,ref,False)["event"]
                prediction={"forecast":[[x]for x in (*cases.report(ref),2)]}
                assert cue(prediction,0,ref)["forecast_all"] and not cue(prediction,0,alt)["forecast_all"]
                examples+=1
    stay=dict(ids=[],text="",blocked=0,reason="end")
    assert quiet(stay) and not quiet(dict(stay,reason="limit")) and not quiet(dict(stay,ids=[9]))
    assert grade.short(dict(stay,text="Five."),"five") and not grade.short(dict(stay,text="Five six."),"five")
    print("Mechanical teacher, opposite assignment and truncation",examples)


if __name__=="__main__":run()
