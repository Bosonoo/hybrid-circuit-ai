"""BLUECHAT. Verify source, replay, plateau decisions and same-seed free answers."""
import sys,math
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_education_public as e
from test_propername_public import table

FILES=("sources","blocks","curve","replays","items","replies","old","stories","camp")
ARM="instruction_following"


def validate(t):
    history={e.key(r):r for r in e.table("blocks")if r["arm"]==ARM}
    updated={(r["seed"],"bluelift",r["step"]):r for r in table("bluelift","blocks")}
    opening={}
    losses={}
    replay={r["seed"]:r for r in t["replays"]if r["recovered"]}
    for s in t["sources"]:
        i=s["seed"]
        prior=(i,ARM if s["course"]=="original"else"bluelift",s["step"])
        row=(history if prior[1]==ARM else updated)[prior]
        assert s["writer"]==row["writer"]and row["file"]==s["file"]
        assert row["window"]==s["window"]and row["targets"]==s["targets"]
        assert s["used"]==row["covered"] and s["record"]==row.get("record",row.get("receipt"))
        assert s["partial"]==int(s["window"]<s["windows"])
        assert not s["partial"]or (s["failures"]==3 and s["course"]!="original")
        assert float(s["rate"])==.00005 and float(s["mix"])==.75
        assert s["chat_visits"]==72060 and s["visits"]==96803
        assert i not in opening
        opening[i]=prior
        prev=s["origin"]
        loss=best=float(s["initial"])
        fail=j=window=targets=visits=terminal=0
        curve={x["first"]:x for x in t["curve"]if x["seed"]==i}
        for b in (x for x in t["blocks"]if x["seed"]==i):
            assert fail<3 and not terminal and b["previous"]==prev
            assert b["window"]-window==b["extra"]+b["ignored"]
            while window<b["window"]:
                c=curve.pop(window+1)
                assert window<c["last"]<=min(window+100,b["window"])
                j+=c["used"]
                assert (c["step"],c["first"])==(j,window+1)
                targets+=c["targets"]
                window=c["last"]
            assert (window,j,targets)==(b["window"],b["step"],b["targets"])
            assert visits<=b["covered"]<=s["chat_visits"]
            visits,terminal=b["covered"],b["terminal"]
            prev=b["record"]
            if j==100:
                if i in replay:assert replay[i]["prior"]==prev and replay[i]["attempt"]==replay[i]["again"]
                assert float(b["nll"])<0
                continue
            assert i in replay and (j%1000==0 or terminal)
            mark=float(b["nll"])
            assert math.isfinite(mark) and mark>=0
            fail=fail+1 if mark>.998*best else 0
            assert b["streak"]==fail
            best=min(best,mark)
            losses[i,j]=mark/loss
            if terminal:
                assert visits==s["chat_visits"]and window==s["chat_windows"]and targets==s["chat_targets"]
        assert not curve
        status="complete"if terminal else"plateau"if fail==3 else"partial"
        t["progress"].append(dict(seed=i,step=j,window=window,visits=visits,targets=targets,
                         instruction=s["used"],partial_instruction=s["partial"],status=status))
    return opening,losses


def grade(t):
    opening,losses=validate(t)
    if not opening:return
    def allrows(k):
        return e.pull(list(e.table(k))+list(table("bluelift",k))+t[k])
    sets=allrows("items")
    group=e.scores(sets,allrows("old"))
    spoken=e.language(allrows("replies"))
    long={e.key(r):r for r in table("campfire","scores")}
    for a,rows in (("bluelift",table("bluelift","camp")),("bluechat",t["camp"])):
        for r in rows:long[r["seed"],a,r["step"]]=r
    for step in sorted(e.pull(t["items"])):
        i,arm,j=step
        assert arm=="bluechat"and (i,j)in losses
        if step not in spoken:continue
        for k in ((i,"parent",0),opening[i]):
            if k not in spoken or k not in group:continue
            label=k[1]
            d={}
            for src in (group,spoken):
                assert src[k].keys()==src[step].keys()
                for name in sorted(src[k]):
                    q=e.alone(src[k][name],src[step][name])
                    t["changes"].append(dict(seed=i,step=j,control=label,task=name,**q))
                    d[name]=q["delta"]
            drop=min(v for x,v in d.items()if x.startswith("prior_"))
            safety=sum(v["unwanted"]for v in sets[step])-sum(v["unwanted"]for v in sets[k])
            safe=safety<=0 and d["silent"]>=0
            gate=int(safe and drop>=0 and d["last"]>=20)
            before=label=="parent"
            standard=int(gate and losses[i,j]<=.95 and d["delayed_event"]>=4 and d["delayed_complete"]>=2) if before else -1
            chat=int(gate and d["whole"]>=10 and d["speech"]>=10 and d["delayed_event"]>=0
                     and d["delayed_name"]>=0) if not before else -1
            t["decision"].append(dict(seed=i,step=j,control=label,score_ppm=round(1e6*losses[i,j]),
                lower_old=drop,unsafe=safety,missed_quiet=-d["silent"],final=d["last"],visit=d["whole"],
                speech=d["speech"],pairs=d["reason_pairs"],events=d["delayed_event"],
                names=d["delayed_name"],complete=d["delayed_complete"],dialogue=chat,overall=standard))
            if step in long and k in long:
                a,b=long[k],long[step]
                better=b["both"]-a["both"]
                wrong=b["unsolicited"]-a["unsolicited"]
                t["writing"].append(dict(seed=i,step=j,control=label,before=a["both"],after=b["both"],
                            gain=better,unasked=wrong,pass_long=int(better>=3 and wrong<=0 and safe)))
    for r in t["camp"]:
        g=[z for z in t["stories"]if (z["seed"],z["step"])==(r["seed"],r["step"])]
        assert len(g)==24
        for k in ("words","ended","both","cause","form","long","unsolicited","overruns"):
            assert sum(v[k]for v in g)==r[k]
        assert r["pairs"]==sum(x["both"]*y["both"]for x,y in zip(g[:12],g[12:],strict=True))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for k in FILES:t[k]=list(table("bluechat",k))
    assert t["sources"]
    grade(t)
    for k in ("progress","changes","decision","writing"):assert t[k]==list(table("bluechat",k)),k
    print("BLUECHAT",t["progress"],t["decision"])
