"""R3WAY. Recreate every move, including before and after both kinds of change."""
from pathlib import Path
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from way_exam import (OUT,CODE,TAGS,SALTS,STYLES,N,PAIRS,SIDE,LIMIT,Pairs,
                      WALK,ALPHA,WAIT,ARRIVE,laws,changed)
from way_world import VECTORS,paths
from canvas_runtime import MAGIC
from canvas_report import read,write,replay,stats,both,UNKNOWN

INTERRUPT=("gate","trade","wording")
DRAWING=(*INTERRUPT,)
QUIET=("missing","black","sealed")


def follow(v,i,boards,style):
    code=v["path"][i]
    assert 0<len(code)<=LIMIT
    x,y=v["origin"][i]
    count=0
    event=-1
    times=[]
    crash=stop=early=False
    clean=(x,y)==(24,24)
    first=second=False
    for t,char in enumerate(code):
        assert not crash and not stop
        switch=changed(style,count)
        if switch and event<0:
            event=t
        surface,d=boards[int(switch)]
        action=ALPHA.index(char)
        if action==WAIT:
            continue
        cx,cy=x,y
        if action==ARRIVE:
            stop=True
            good=d[y,x]==0
        else:
            u,vv=VECTORS[action]
            x=max(0,min(SIDE-1,x+u))
            y=max(0,min(SIDE-1,y+vv))
            count+=1
            crash=surface[y,x]==1
            good=not crash and d[cy,cx]>0 and d[y,x]==d[cy,cx]-1
        if not times:
            first=bool(good and t<=96)
        if switch and not early:
            second=bool(good and t-event<=96)
            early=True
        clean=bool(clean and good)
        times.append(t)
    assert [x,y]==v["finish"][i] and (stop or crash or len(code)==LIMIT)
    if style in ("missing","sealed"):
        first=arrive=not times
    elif style=="black":
        arrive=event>=0 and count==WALK and not early
    else:
        arrive=stop and boards[-1][0][y,x]==2
        if style in INTERRUPT:
            arrive=arrive and event>=0
    exact=bool(clean and first and arrive and (style not in INTERRUPT or second))
    back=[k-event for k in times if event>=0 and k>=event]
    return dict(arrived=arrive,first=first,second=second,shortest=exact,crash=crash,
                moved=bool(times),latency=times[0] if times else -1,delay=min(back,default=-1),
                count=count)


def trip(doc,w,tag,style,law,boards):
    q=doc["cases"][style][law]
    film=q["film"]
    if law=="live" and style=="gate":
        proof=film["load"]
        assert proof["time"]==17 and proof["bytes"]==301574*N+len(MAGIC)+32 and len(proof["stamp"])==32
    else:
        assert not film["load"]
    values=[]
    for i in range(N):
        chain=[*doc["setup"],q["reply"]]
        pos=[24,24]
        taught=True
        for j,rec in enumerate(chain):
            assert rec["start"][i]==pos
            page,n,m,ok=replay(rec["actions"][i],pos,rec["finish"][i],rec["active"][i])
            pos=rec["finish"][i]
            if j<2:
                name=w.rows[i][j].answer.capitalize()+"."
                taught &= rec["update"][i] and rec["words"][i]==name and not rec["cap"][i]
                taught &= not rec["actions"][i] and ok
        assert film["origin"][i]==pos
        name=UNKNOWN if style=="missing" else w.names[i]
        spoken=rec["words"][i]==name and not rec["cap"][i] and not rec["actions"][i] and ok
        direct=follow(film,i,boards[i],style)
        other=follow(film,i,boards[(i+PAIRS)%N],style)
        mark=dict(**direct,setup=taught,speech=spoken,donor=other["shortest"])
        draw=q["drawing"]
        mark.update(ink=False,other_ink=False)
        if draw is not None:
            assert style in DRAWING and draw["start"][i]==film["finish"][i]
            page,n,m,ok=replay(draw["actions"][i],draw["start"][i],draw["finish"][i],
                              draw["active"][i])
            done=ok and n==m==1 and not draw["cap"][i] and draw["words"][i]==name
            for k,col in ((i,"ink"),((i+PAIRS)%N,"other_ink")):
                goal=set(torch.where(w.target[k].flatten()>0)[0].tolist())
                mark[col]=bool(done and page==goal)
        else:
            assert style not in DRAWING or law not in ("live","exchange")
        mark["joint"]=bool(taught and spoken and direct["shortest"] and
                           (style not in DRAWING or mark["ink"]))
        mark["exchanged"]=bool(taught and spoken and other["shortest"] and mark["other_ink"])
        values.append(mark)
    raw={k:np.array([x[k] for x in values],float) for k in values[0]}
    cell={k:v.reshape(2,PAIRS).mean(0) for k,v in raw.items()
          if k not in ("latency","delay","count")}
    for k in ("shortest","speech","ink","joint","donor","exchanged"):
        cell["pair_"+k]=both(raw[k])
    return cell,raw

def bars(style,law):
    if law=="exchange":
        return dict(pair_exchanged=75),{}
    if law!="live":
        return {},{}
    minimum=dict(setup=90,speech=90,pair_shortest=80,pair_joint=75,first=90,arrived=90)
    if style in INTERRUPT:
        minimum.update(second=90,ink=85)
    if style=="gate":
        minimum.update(gain_exchange=50,gain_dark=50,gain_isolated=50)
    if style in QUIET:
        minimum.update(pair_shortest=90,arrived=95)
    return minimum,dict(crash=1)


def grade():
    torch.set_num_threads(1)
    root=OUT/CODE
    rows,intervals=[],[]
    worlds={s:Pairs(s) for s in SALTS}
    maps={(s,k):[[(u,paths(u)) for u in w.worlds(k,i)] for i in range(N)]
          for s,w in worlds.items() for k in STYLES}
    for tag in TAGS:
        report=read(root/(tag+"_test.json"))
        body=read(OUT/"R3CANVASR"/(tag+"_test.json"))["models"]
        field=read(OUT/"R3DC"/(tag[0]+"S"+tag[1]+"_fit.json"))["model"]
        assert report["tag"]==tag and report["models"]==dict(**body,field=field)
        assert report["ended"]>=report["started"]
        for s,w in worlds.items():
            doc=report["panels"][str(s)]
            assert doc["proof"]==w.stamp and set(doc["cases"])==set(STYLES)
            for k in STYLES:
                assert set(doc["cases"][k])==set(laws(k))
                scores={law:trip(doc,w,tag,k,law,maps[s,k]) for law in laws(k)}
                for law,(vals,raw) in scores.items():
                    mark=dict(model=tag[0],seed=int(tag[-1]),salt=s,style=k,law=law)
                    for alt in laws("gate")[1:]:
                        key="gain_"+alt
                        if law=="live" and alt in scores:
                            vals[key]=vals["pair_shortest"]-scores[alt][0]["pair_shortest"]
                        else:
                            mark[key]=""
                    low,high=bars(k,law)
                    row=stats(vals,mark,low,high,intervals)
                    for name in ("latency","delay","count"):
                        y=raw[name]
                        good=y[y>=0]
                        row[name]=float(good.mean()) if len(good) else ""
                    row.update(required=int(bool(low)))
                    rows.append(row)
                    if low:
                        print(tag,s,k,law,round(row["pair_shortest"],1),round(row["pair_joint"],1),
                              row["failed"],flush=True)
    write(root/"per_panel.csv",rows)
    write(root/"intervals.csv",intervals)


if __name__=="__main__":
    grade()
