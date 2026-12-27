"""FIELDKIT synthetic positive and negative fixtures, including hidden labels and refusal."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fieldkit_cases as c
import fieldkit_read as f
import fieldkit_grade as g
import worldschool_balance as vocab
from test_fieldkit_public import recount
from random import Random
import briar_prose as bp
import briar_scenes as s

def response(text):
    return dict(text=text,ids=[]if not text else [10],reason="end",blocked=0)


def control(case,salt=0):
    # Use known prose to smoke-test the reader with an explicitly written gold example.
    scene=("The ship needs help",case["device"],case["bad"],"to "+case["act"],case["final"],case["result"])
    text,event=bp.render(Random(123+salt),scene,"Tess",case["person"],salt%len(bp.FRAMES))
    replies={k:response(case[k])for k in g.GOALS}
    replies.update(story=response(text),delay=response(""))
    resume=list(map(response,("four","Tess",case["person"])))
    return replies,resume


def test(src):
    xs=c.cases()
    assert c.check(xs)==f.FIXED
    ids=vocab.encoder(src)
    vis=c.stimuli(xs,ids)
    assert c.stamp(vis)==f.INPUTS
    items=[]
    for mode in c.MODES:
        for key in c.GROUPS:
            rows=xs[mode][key]
            for j,case in enumerate(rows):
                source=xs[mode][key if mode=="taught"else key[:2]+"0"][j]
                replies,after=control(source,j)
                x=g.score(case,replies,after)
                positive=int(mode=="taught"or key.endswith("0"))
                assert x["person"]==x["device"]==x["coupled"]==1
                assert x["verb"]==x["result"]==x["event"]==x["complete"]==positive,(j,key,mode,x)
                items.append(dict(mode=mode,group=key,j=j,case=c.stamp(case),**x))
                if mode=="blind":continue
                r=dict(replies,delay=response("All right"))
                assert not g.score(case,r,after)["complete"]
                v=g.score(case,dict(replies,story=dict(replies["story"],reason="limit")),after)
                assert not v["complete"]and not v["form"]
                v=g.score(case,replies,[response("three"),*after[1:]])
                assert not v["complete"]
                v=g.score(case,replies,[after[0],response("Tim"),after[-1]])
                assert not v["complete"]
                # Outcome before the action, wrong item, wrong worker, omitted verb or denial.
                who=case["person"]
                action=who+" used the "+case["device"]+" to "+case["act"]+". "
                result=case["final"]+"."
                assert g.event(case,g.sentences(action+result))["event"]
                for alt in (result+" "+action,action.replace(case["device"],case["bad"])+result,
                            action.replace(who,case["other"])+result,action.replace("used","never used")+result,
                            action.replace(case["verb"],case["contrary"])+result):
                    assert not g.event(case,g.sentences(alt))["event"],(j,key)
    a,b=recount(items)
    assert a["complete"]==96 and a["transfer"]and b["complete"]==48 and not b["transfer"]
    print("FIELDKIT 96 supported and 96 blind histories, causal swaps, omissions, refusal and recall checked")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test(Path(sys.argv[1]))
