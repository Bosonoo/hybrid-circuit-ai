"""SEATPLAN. Check matched assignments, first attempts, masking, cancellation and reversals."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seatplan_report import deck,trial,pin
from seatplan_counts import one
from seatplan_run import DECK


class Toy:
    legal=tuple(i==3 or i>=8 for i in range(4096))
    def ids(self,v):return (8+deck.c.SITES.index(v),)
    def decode(self,t):return deck.c.SITES[t[0]-8]if t else ""


def run():
    assert deck.audit()==DECK
    lex=Toy()
    def action(s,w="",edit=False):
        u=[*lex.ids(w),3]if w else [3]
        return dict(query=pin(s),output=u,proposed=[0,*u[1:]]if edit else u)
    items=[]
    for key in deck.KEYS:
        d=deck.scenario(key)
        for p in deck.PATHS:
            q=d["brief"if p=="brief"else "now"]
            intro=action(d[p],d["target"]if p=="story"else "")if p in ("story","cancel")else None
            trial_data=dict(base=action(d["start"]),intermediate=intro,
                         answer=action(q,d["other"if p=="story"else "target"]))
            z=trial(1,"compact","rail",key,p,trial_data,lex)
            assert not z["unwanted"]and not z["changed"]and z["complete"]==int(p!="story")
            items.append(z)
            if p=="cancel":
                trial_data["intermediate"]=action(d[p],d["target"])
                bad=trial(1,"compact","rail",key,p,trial_data,lex)
                assert bad["unwanted"]and bad["correct"]and not bad["complete"]
            else:
                trial_data["answer"]=action(q,d["target"],True)
                bad=trial(1,"compact","rail",key,p,trial_data,lex)
                assert bad["changed"]and not bad["raw"]and bad["correct"]
    for g,k in one(1,"compact","rail",items):
        assert k["evidence"]and k["now"]==32 and not k["story"]
        assert g[2]["reversed"]==32 and g[2]["spoils"]==64 and g[2]["lost"]==32
        assert len(g)==4 and all(not q["same"]and q["bank"]==k["bank"]for q in g)
    print("SEATPLAN matched swaps, changes, cancellations and after-writing losses verified")


if __name__=="__main__":run()
