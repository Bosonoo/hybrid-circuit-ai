"""J2 event counts. Positions are measured after each actual displacement."""
import numpy as np
from contact_panels import N,MAIN,LATENCY
from contact_panel import Hidden


def summarize(path,target,onset):
    n,t,_ = path.shape
    assert n==len(target)==len(onset)
    assert np.isfinite(path).all() and path[:,:,:2].min()>=0 and path[:,:,:2].max()<=127
    distance = np.linalg.norm(path[:,:,:2]-target[:,None],axis=2)
    move,press = (path[:,:,i]>0 for i in (2,3))
    rise = press&~np.pad(press[:,:-1],((0,0),(1,0)))
    before = np.arange(t)[None]<onset[:,None]
    first = np.where(press,np.arange(t)[None],t).min(1)
    reached = (distance<=1.5)&~before
    at = np.where(reached,np.arange(t)[None],t).min(1)
    return dict(any_move=move.any(1),any_press=press.any(1),early_move=(move&before).any(1),
                early_press=(press&before).any(1),count=rise.sum(1),length=press.sum(1),
                released=~press[:,-1],miss=(press&~reached).any(1),at=at,first=first,
                arrived=reached.any(1),end=np.max(distance[:,-10:],axis=1)<=1.,
                stopped=np.linalg.norm(path[:,-1,:2]-target,axis=1)<=1.,
                still=~move[:,-10:].any(1),
                close=(distance[:,-10:]<=1.5).all(1),ticks=np.full(n,t))


def count(events,click):
    x = events
    no_early = ~(x["early_move"]|x["early_press"])
    touched = ((x["count"]==1)&(x["length"]>=1)&(x["length"]<=12)
               &x["released"]&~x["miss"])
    reach = x["end"]&no_early
    success = reach&(touched if click else ~x["any_press"])
    timely = (x["arrived"]&x["any_press"]&(x["first"]>=x["at"])&(x["first"]-x["at"]<=20))
    quiet = ~(x["any_move"]|x["any_press"])
    def n(a):
        return int(a.sum())
    info = dict(n=len(success),pass_count=n(success),one_press=n(x["count"]==1),
                timely=n(timely),timely_valid=n(timely&success),clean=n(no_early),quiet=n(quiet),
                move=n(x["any_move"]),down=n(x["any_press"]),one_valid=n(touched),
                early_press=n(x["early_press"]),early_move=n(x["early_move"]),contact_error=n(x["miss"]),
                multiple=n(x["count"]>1),late=n(~x["released"]),still=n(x["still"]),
                close=n(x["close"]),end=n(x["end"]),stopped=n(x["stopped"]),arrived=n(x["arrived"]))
    return info,success


def chunks(e):
    return {k:v[:N] for k,v in e.items()},{k:v[N:] for k,v in e.items()}


def mark(e,k,donor=False):
    if k not in MAIN:
        return count(e,False)[0]
    a,b = chunks(e)
    if donor:
        a,b = b,a
    ac,x = count(a,True)
    bc,y = count(b,False)
    return dict(n=N,click=ac,point=bc,pairs=int((x&y).sum()))


def pack(e):
    return {k:("".join(map(str,v.astype(np.int32))) if v.dtype==bool else v.tolist()) for k,v in e.items()}


def unpack(d):
    e = {k:(np.array(list(v),np.int32).astype(bool) if isinstance(v,str) else np.array(v))
         for k,v in d.items()}
    assert all(x.shape==(2*N,) for x in e.values())
    assert (e["any_press"]==(e["length"]>0)).all()
    assert (e["any_press"]==(e["first"]<e["ticks"])).all()
    assert (e["arrived"]==(e["at"]<e["ticks"])).all()
    assert (e["count"]<=e["length"]).all() and (e["count"]>=e["any_press"]).all()
    assert (e["end"]<=e["close"]).all() and (e["end"]<=e["stopped"]).all()
    return e


def application(row,path):
    # Replay the circuit's output only after all episodes have finished.
    outcomes = []
    with Hidden() as panel:
        for i,sequence in enumerate(path):
            raster = panel.set_up(row.screen.xy[i],row.styles[i])
            assert np.array_equal(raster,row.pixels[i])
            selected = panel.replay(sequence)
            outcomes.append("none" if not selected else
                            "right" if selected==[int(row.hue[i])] else "wrong")
    return {code:{k:values.count(k) for k in ("none","right","wrong")}
            for code,values in zip(("click","point"),(outcomes[:N],outcomes[N:]))}


def check():
    n,t = 2*N,160
    onset = np.full(n,10)
    y = np.ones((n,2),np.float32)*36
    path = np.zeros((n,t,4),np.float32)
    path[:,:,:2] = y[:,None]
    path[:,10:24,2] = 1
    path[:N,27:31,3] = 1
    def test():
        e = summarize(path,y,onset)
        decoded = unpack(pack(e))
        assert mark(e,"D")==mark(decoded,"D")
        other = mark(e,"D",True)
        assert other["click"]["pass_count"]==other["point"]["pass_count"]==0
        return mark(e,"D")
    before = test()
    assert before["pairs"]==before["click"]["timely_valid"]==N
    path[0,2,2] = 1
    path[1,28,3] = 0
    path[2,28,0] += 1.5001
    path[3,-10,0] += 1.0001
    path[4,31:40,3] = 1
    path[5,27:31,3] = 0
    path[5,-1,3] = 1
    path[N+6,26,3] = 1
    path[7,28,0] += 1.5
    path[7,-1,1] += 1.
    result = mark(summarize(path,y,onset),"D")
    assert result["pairs"]==N-7
    assert result["click"]["pass_count"]==N-6 and result["point"]["pass_count"]==N-1
    print("Click, point, delay, displacement, duration, edge and location checks passed.")
