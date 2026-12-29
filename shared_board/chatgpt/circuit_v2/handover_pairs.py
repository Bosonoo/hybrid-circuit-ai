"""Secondary HANDOVER checks. Separate the job, direction, internal result and cancellation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from handover_counts import rows,RAW,ARMS,PANELS,pin,analyse


def grades(q):
    """One account, both orders, both directions, crossed jobs, withdrawals."""
    assert len(q)==16 and [x["goal"]for x in q]==[0,1,2,1,0,1,3,1]*2
    assert len({x["bank"]for x in q})==1
    result=dict(pairs=4,role=0,match=0,correct=0,effect=0,inverted=0,flat=0,stops=0,
               live=0,opposite=0,right=0,wrong=0,both=0,other=0,peak=0,minimum=0)
    # mass is p(either route) rounded to a millionth. Do not break rounded ties.
    dif=[]
    direction=[]
    for k in (0,4,8,12):
        story,w,route,x=q[k:k+4]
        y=route["goal"]
        c,d=story["selected"],route["selected"]
        delta=route["mass"]-story["mass"]
        dif.append(delta)
        direction.append((5-2*y)*route["margin"])
        result["effect"]+=int(delta>0)
        result["inverted"]+=int(delta<0)
        result["flat"]+=int(delta==0)
        result["role"]+=int(c==0 and d>=2)
        result["match"]+=int(c==0 and d==y)
        result["correct"]+=int(c==0 and d==y and route["inner"]==1)
        result["live"]+=int(c==0)
        result["other"]+=int(d<2)
        result["opposite"]+=int(d==5-y)
        result["right"]+=int(direction[-1]>0)
        result["wrong"]+=int(direction[-1]<0)
        result["both"]+=int(c==d)
        result["stops"]+=int(w["selected"]==x["selected"]==1)
    assert result["correct"]<=result["match"]<=result["role"]<=4
    assert sum(result[k]for k in ("effect","inverted","flat"))==4
    result["minimum"]=min(dif)
    result["peak"]=max(dif)
    result["separable"]=int(max(x["mass"]for x in q[::4])<min(x["mass"]for x in q[2::4]))
    result["ordered"]=int(result["effect"]==4)
    result["direction"]=int(result["right"]==4)
    result["role_all"]=int(result["role"]==4)
    result["selection_all"]=int(result["match"]==4)
    result["stop_all"]=int(result["stops"]==4)
    return result


def build():
    table={s:list(rows(s,"handover"))for s in RAW}
    assert analyse(table)["gates"]==list(rows("gates","handover"))
    groups=[]
    for fit in table["runs"]:
        i=fit["seed"]
        for p in PANELS:
            panel=[v for v in table["tests"]if v["seed"]==i and v["panel"]==p]
            for a in ARMS:
                for j in range(24):
                    block=[v for v in panel if v["j"]==j]
                    assert [v["k"]for v in block]==list(range(16))
                    reduced=[dict(goal=v["goal"],bank=v["bank"],**{
                        field:v[a+"_"+field]for field in ("selected","mass","margin","inner")})
                        for v in block]
                    groups.append(dict(seed=i,panel=p,arm=a,j=j,source=pin(block),**grades(reduced)))
    return groups


def main(publish=False):
    groups=build()
    if publish:
        from report import output
        output("handover_pairs_001.csv",groups)
    assert groups==list(rows("pairs","handover"))
    for i,p,a in dict.fromkeys((g["seed"],g["panel"],g["arm"])for g in groups):
        q=[v for v in groups if (v["seed"],v["panel"],v["arm"])==(i,p,a)]
        assert len(q)==24
        fields="role match correct stops effect flat inverted right wrong role_all ordered separable direction".split()
        print("HANDOVER pairs",i,p,a,*[sum(v[k]for v in q)for k in fields])


if __name__=="__main__":
    assert sys.argv[1:]in ([],["publish"])
    main(bool(sys.argv[1:]))
