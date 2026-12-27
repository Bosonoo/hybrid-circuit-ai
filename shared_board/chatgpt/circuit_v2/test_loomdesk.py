"""LOOMDESK scoring controls, executable before training or without a simulator."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loomdesk_counts import worlds,evaluate,answer,probe,SCALE,verify


def clean(seed):
    plan=worlds.plans(seed)
    assert len(plan)==13
    assert sum(len(q["turns"])for q in plan)==68
    assert plan[10]["turns"][1][1]==plan[11]["turns"][1][1]==plan[12]["turns"][1][1]==plan[0]["turns"][1][1]
    assert len({case["scene"]for task in plan[:10]for _,_,case in task["turns"]})==62
    for index,p in enumerate(plan[:10]):
        a,b=p["roles"]
        for k,(role,prompt,env)in enumerate(p["turns"]):
            if role=="story":continue
            text={"holder":a[1],"place":a[2],"follow":b[2]}.get(role,"")
            assert answer(p,role,text,True)and not answer(p,role,text,False)
            assert not answer(p,role,"no answer",True)
            n=int(bool(text))
            x=dict.fromkeys(SCALE,0)
            x.update(heard=prompt,recognised=1,voice=1,up=1,proposals=1+n,nonzero=n,state="a",submit=n,
                     text=text,send=text,snapshot=None,action="abc")
            y=dict(text=text,ended=True,pieces=1+n,state="a",attempts=0)
            z=evaluate(p,k,x,y)
            assert z["ok"]==1
            for key,value in (("heard",None),("recognised",2),("issue",1),("wrong",1),("bad",1),
                              ("late",1),("up",0),("pending",1),("early",1),("state","wrong"),
                              ("double",1),("timeout",1),("text",text+"a"),("send","no answer"),("submit",1-n)):
                assert not evaluate(p,k,dict(x,**{key:value}),y)["ok"]
            if not n:assert evaluate(p,k,dict(x,nonzero=1),y)["excess"]==1
    z=dict(dropped=1,retries=1,parity=1,state=1,safe=1,submit=1,chars=2)
    assert probe(z,"drop")and not probe(dict(z,dropped=0),"drop")
    w=dict(issue=11,withdrawn=1,typed=0,pending=0,released=1,up=1,late=0,wrong=0,submit=0)
    assert probe(w,"withdraw")and not probe(dict(w,released=2),"withdraw")
    assert not probe(w,"exchange")and probe(dict(w,typed=1),"exchange")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for seed in (1,2,3):clean(seed)
    print("LOOMDESK scorer rejected altered prompts, states, deliveries, quiet movement and late releases.")
    if sys.argv[1:]==["--scores"]:verify()
