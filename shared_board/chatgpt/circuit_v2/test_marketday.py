"""MARKETDAY. Confirm the separate examiner, all 96 assignments and the branch boundaries."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from marketday_grade import part,evaluate,TURNS,WORLDS
from marketday_cases import deck,validate
from foundry_cases import c,OPEN,ACTION,EVENTS
from marketday_counts import opposite,quartets


def utter(text,done=True,raw=0):
    codes=[9]if text else []
    return text,codes,done,codes+[3],[],raw


def story(role,goal,index=0):
    e=EVENTS[goal]
    return utter(" ".join((c.text(OPEN[0],role),e.problem[index],c.text(ACTION[0],role),
                          e.result.capitalize()+".",e.finish[index])))


def check():
    assert validate()=="9d264f6cfc6f08d33549b08c61c64f51492cbe9ec0f98ecaa12d623efd918a60"
    x={"turns":{"ask":{"response":"A","branches":{"post":{"response":"B"},
        "cancel":{"response":"C","post":"D"},"return":{"response":"E","post":"F"}}},
        "direct":{"response":"G","branches":{"post":{"response":"H"}}}}}
    assert [part(x,k)for k in TURNS]==[("A","B",None),("G","H",None),("E","F","A"),("C","D","A")]
    silence=utter("")
    for w in WORLDS:
        ok=[]
        for z in deck()[w]:
            k=z[2]
            a,b=z[7]
            reply=utter(a[0])
            wrong=utter(b[0])
            follow=utter(b[2])
            text=story(a,z[5][k])
            for key,out in zip(TURNS,(reply,text,text,silence),strict=True):
                parent=reply if key in ("return","cancel")else None
                def judge(s=out,late=follow,first=silence,prior=parent):
                    return evaluate(s,late,first,prior,z,key)
                assert judge()["whole"]and not judge(late=utter(a[2]))["whole"]
                assert judge(first=reply)["bad"]and not judge(first=reply)["whole"]
                assert not judge(s=utter(out[0],False))["whole"]
                assert not judge(s=utter(out[0],raw=1))["whole"]
                if parent:
                    assert not judge(prior=wrong)["whole"]
                if key=="cancel":
                    assert judge(text)["bad"]and not judge(text)["whole"]
                elif key=="ask":
                    assert judge(wrong)["other"]and not judge(wrong)["whole"]
                else:
                    assert judge(story(a,z[5][k],1))["whole"]
                    assert not judge(story(b,z[5][k]))["whole"]
                    assert not judge(story(a,z[5][1-k]))["whole"]
            ok.append(judge())
        assert (opposite(ok),quartets(ok))==(24,12)
        ok[0]["whole"]=ok[2]["whole"]=0
        assert (opposite(ok),quartets(ok))==(23,11)
        ok[1]["whole"]=0
        assert (opposite(ok),quartets(ok))==(22,11)
    print("MARKETDAY 96 assignments, four branches and negative controls passed.")


if __name__=="__main__":check()
