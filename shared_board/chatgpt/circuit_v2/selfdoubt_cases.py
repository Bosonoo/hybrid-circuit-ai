"""SELFDOUBT. Public arithmetic for the matched look-back decisions."""
import math

CHANGES=("sham","distribution","agreement","both","memory","forecast")
PHASES=("write","read")
SCORES=("peak","entropy","mismatch")


def outcome(x,request):
    return x["forced"] if request else x["deny"]


def compare(left,right,phase):
    assert left["draw"]==0 and right["draw"]==1 and left["j"]==right["j"]
    assert left["phase"]==right["phase"]==phase and left["different"]==right["different"]
    eligible=int(left["different"] and all(x["active"] and (phase=="write" or x["aside"])
                                            for x in (left,right)))
    advantage=[x["forced"]-x["deny"] for x in (left,right)]
    diff=advantage[0]-advantage[1]
    useful=eligible*int(diff!=0)
    scores={}
    for key in SCORES:
        v=(left[key]-right[key])*(-1 if key=="peak" else 1)
        scores[key+"2"]=useful*(1 if abs(v)<=1.e-12 else 2*int(v*diff>0))
    return dict(j=left["j"],phase=phase,eligible=eligible,useful=useful,
                change=diff,**scores)


def tally(rows,pairs,arm,subset):
    assert len(rows)==24 and len(pairs)==12 and arm in CHANGES
    valid={x["j"] for x in pairs if x["eligible"]}
    b=[x for x in rows if x["j"] in valid or not subset]
    x=sum(y[arm] for y in b)
    hit=sum(outcome(y,y[arm]) for y in b)
    original=sum(y["own"] for y in b)
    attempts=sum(y["request"] for y in b)
    net=10*hit-x
    diff=10*original-attempts-net
    flipped=sum(int(y[arm]!=y["request"]) for y in b)
    decisive=sum(t["useful"] for t in pairs)
    score={k+"2":sum(t[k+"2"] for t in pairs) for k in SCORES}
    passed=int(decisive>=4 and flipped>=2 and diff>=10)
    data=dict(arm=arm,subset=int(subset),cases=len(b),eligible_pairs=len(valid),contrast=decisive,
              available=sum(y["exists"] for y in b),active=sum(y["active"] for y in b),
              denied=sum(y["deny"] for y in b),forced=sum(y["forced"] for y in b),
              original=original,requests=attempts,actual_repairs=sum(y["own"]*(1-y["deny"]) for y in b),
              actual_spoils=sum(y["deny"]*(1-y["own"]) for y in b),witness=sum(y["strict"] for y in b),
              changed=flipped,looks=x,hits=hit,score10=net,loss10=diff,
              more=sum((1-y["own"])*outcome(y,y[arm]) for y in b),
              less=sum(y["own"]*(1-outcome(y,y[arm])) for y in b),
              repairs=sum((1-y["deny"])*outcome(y,y[arm]) for y in b),
              spoiled=sum(y["deny"]*(1-outcome(y,y[arm])) for y in b),
              **score,confidence=int(subset and arm=="distribution" and passed and 2*score["peak2"]>=3*decisive),
              agreement=int(subset and arm=="agreement" and passed and 2*score["mismatch2"]>=3*decisive))
    assert hit==original+data["more"]-data["less"]==data["denied"]+data["repairs"]-data["spoiled"]
    if arm=="sham":
        assert not flipped and not diff and not data["more"] and not data["less"]
    return data


def summarize(rows):
    assert len(rows)==48
    rec={(x["j"],x["phase"],x["draw"]):x for x in rows}
    assert len(rec)==len(rows)
    for x in rows:
        assert x["request"]==x["sham"] and outcome(x,x["request"])==x["own"]
        assert all(math.isfinite(v) for v in x.values() if isinstance(v,float))
    pairs=[]
    result=[]
    for phase in PHASES:
        b=[x for x in rows if x["phase"]==phase]
        p=[compare(rec[j,phase,0],rec[j,phase,1],phase) for j in range(12)]
        pairs.extend(p)
        for subset in (0,1):
            for arm in CHANGES:
                result.append(dict(phase=phase,**tally(b,p,arm,subset)))
    return dict(pairs=pairs,summary=result)
