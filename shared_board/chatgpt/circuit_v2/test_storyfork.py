"""Construction controls. No checkpoint needed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storyfork_counts as t
import storyfork_cases as c


def test():
    n=0
    empty=(set(),set())
    for i in (1,2,3):
        deck=c.deck(i)
        assert t.pin(deck)==t.PINS[i-1]
        for j,(start,roles,*_) in enumerate(deck):
            item,actor,place=roles[0]
            entry=t.SCENES[item]
            for k,(before,method,after) in enumerate(entry.lessons):
                action=t.ev.START[(j+k)%len(t.ev.START)].replace("*",actor).replace("@",method).replace("~",item)
                def trial(a=before,b=action,d=after):
                    return " ".join(("It was very early in the morning at the "+place+".",a,b,d,
                        "Someone came forward and thanked everyone for the help.",
                        "It was the best part of an otherwise ordinary day."))
                def score(x,k=k,done=True):return t.analyse(x,roles,k,done,empty)
                orig=trial()
                wanted=score(orig)
                assert wanted["whole"]==wanted["exact"]==1,(wanted,item,k)
                assert not score(orig,done=False)["exact"]
                assert not score(trial(b=action.replace(actor,roles[1][1])))["exact"]
                assert not score(trial(b=action.replace(item,roles[1][0])))["exact"]
                for other in ((k+1)%3,(k+2)%3):
                    other_start,_,result=entry.lessons[other]
                    assert not score(orig,other)["exact"]
                    assert not score(trial(d=result))["exact"]
                    assert not score(trial(a=other_start))["whole"]
                    assert not score(orig+" "+result)["exact"]
                assert not score(before)["exact"]
                n+=1
    print(n,"known solutions checked for problem, role, ordering, ending, rival and termination")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
    if "--scores"in sys.argv:t.verify()
