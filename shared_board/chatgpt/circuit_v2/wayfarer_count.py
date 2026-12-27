"""Public arithmetic. Keep repeated prompts separate from independent problems."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_routebook_public import total


def gate(steps,spoken,usual,withheld,linked):
    # No access to raw outputs, network or identity. A narrow primary pass can
    # coexist with a broader language failure.
    assert len(withheld)==8
    new=sum(withheld)
    usable=int(steps["practice"]>=297 and steps["monitor"]>=104 and steps["reserved"]>=103 and
               usual>=103 and min(withheld)>=90)
    delayed=int(steps["delayed"]and usual>=103)
    worked=int(linked["journeys"]>=22 and linked["direct"]>=36 and linked["four_direct"]>=6
               and linked["success"]>=12 and linked["four_success"]>=2 and linked["wait"]==48)
    return dict(usual=usual,least=min(withheld),novel=new,spoken=spoken["visit_complete"],
                unwanted=spoken["visit_unwanted"],story_false=spoken["unsolicited"],
                late=delayed,usable=usable,kept=spoken["held"],writer=spoken["creative_gain"],
                linked=worked,integrated=usable*spoken["held"]*spoken["creative_gain"]*worked)


def contrast(runs):
    d={(q["seed"],q["arm"]):q for q in runs}
    assert len(d)==len(runs)
    for i in (1,2,3):
        for test,a,b in (("forms","single","varied"),("forms","anchor","combined"),
                         ("practice","single","anchor"),("practice","varied","combined")):
            if (i,a)not in d or (i,b)not in d:continue
            x,y=d[i,a],d[i,b]
            gain=y["novel"]-x["novel"]
            familiar=y["usual"]-x["usual"]
            visits=y["spoken"]-x["spoken"]
            added=int(y["unwanted"]>x["unwanted"]or y["story_false"]>x["story_false"])
            meets=(gain*10>=8*114 and familiar>=-3) if test=="forms"else(visits>=10 and not added)
            yield dict(seed=i,test=test,base=a,candidate=b,gain=gain,usual_gain=familiar,visit_gain=visits,
                       extra=added,prefer=int(meets and y["usable"] and y["kept"]))


def connected(rows):
    assert len(rows)==288
    whole=[]
    for part in (0,2):
        for lead in ("self","true","opposite"):
            x=[v for v in rows if int(v["part"])==part and v["lead"]==lead]
            counts,_=total(x)
            whole.append(dict(part=part,lead=lead,**counts))
    return whole
