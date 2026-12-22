"""Tests of case construction, refusal and strict two-way measurement."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import editdesk_cases as task
import editdesk_measure as m


def simulate():
    assert task.lock()=="d7358cf4999a2a87f5822f24147106465d75157846d5b59f6e59dc71687eda82"
    q=task.row(0,0,"keep")
    assert q["mode"]=="name"
    def entry(k,text,doc,point,after,first=None):
        dest=task.EXPECT[k]
        file=first==3
        return dict(stored=text if dest==0 else doc,doc=doc,text=text,
         receipt=dict(complete=1,review=after,before=point,owner=1,first=dest if first is None else first,
         initial=[0.,1.,0.],early=0,wrong=0,double=0,presses=int(dest!=2),applied=int(dest!=2),ticks=45,
         total_raw=int(dest!=2),light=int(file),view=int(file),down=0,opened=-1 if dest==2 else dest,
         submitted=int(dest!=2),closed=int(dest==2),visible="same"))
    intro=entry("intro","Emma","","a","b")
    rival=entry("intro","Jaime","","a","g")
    def simulate_side(branch,correct=True):
        data={}
        def add(part,row,arm="own"):
            data["0_"+part+"_"+branch+"_"+arm]=row
        name=task.WORDS[0] if branch=="change" else "Emma"
        add("check",entry("check","OK","Emma","b","c"))
        for arm in task.BRANCH:
            paper={"swap":"Jaime","blank":""}.get(arm,"Emma")
            answer="Emma" if not correct and arm=="own" else name
            if branch=="keep":
                answer=dict(blank="Wrong",deny="Wrong",swap="Jaime").get(arm,name)
            add("read",entry("read",answer,paper,"c","d",3 if arm!="deny" else 1),arm)
        sentence=name+" picked up the "+q["item"]+" on the way home."
        add("write",entry("write",sentence,"Emma","d","e"))
        add("quiet",entry("quiet","",sentence,"e","f"))
        return m.measure(0,0,branch,intro,rival,data)
    a=simulate_side("keep")
    b=simulate_side("change")
    c=simulate_side("change",False)
    assert a["strict"]==b["own"]==a["hist"]==b["hist"]==1
    assert c["introduced"]==1 and not c["hist"]
    pair=m.contrast(a,b)
    assert pair["both"] and pair["own"] and not pair["deny"]
    assert not m.total([a,b],[pair])["passed"]
    z=m.flags("quiet",dict(intro["receipt"],down=1))
    assert z["attempt"] and z["action"] and z["quiet_bad"] and z["violation"]
    print("EDITDESK synthetic checks passed")


if __name__=="__main__":
    simulate()
