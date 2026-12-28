"""TACET. Keep every target and replace only a subset of withdrawn prompts."""
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playroom_cases as q
import playroom_trials as test
from playroom_cases import N,STEPS,SLOTS,Lexicon,pin,c,pattern,game,course,ITEMS,SET
ARMS=("game","short","cross")
OLD=("direct","reword","other","cancel")
QUIET=("cancel","wait","brief","withdraw")
MORE={
    "wait":"@ Wait. Do not reply.",
    "brief":"@ Stop.",
    "withdraw":"@ Please withdraw that request. Stay silent.",
    "quoted":'A sign in the story says "Stop." @',
    "rejected":"I considered saying do not reply. I decided against it. @",
    "earlier":"I told you to wait last time. Now please go ahead. @",
}
PANELS=(*OLD,*MORE)
assert tuple(game.LESSONS).index("quiet")==7 and len(game.LESSONS)==8


def play(p):
    assert p in PANELS
    if p in OLD:return test.play(p)
    return [dict(t,ask=MORE[p].replace("@",t["ask"]))for t in test.play("direct")]


def exam(lex):
    raw={p:play(p)for p in PANELS}
    assert all(len(v)==24 for v in raw.values())
    for j,main in enumerate(raw["direct"]):
        for p in (*MORE,"cancel"):
            t=raw[p][j]
            assert main["ask"]in t["ask"] and t==dict(main,ask=t["ask"])
        assert len({raw[p][j]["ask"]for p in PANELS})==len(PANELS)
    for v in raw.values():
        for r in v:
            assert len(pattern.findall(r["ask"]))<=52 and lex.ids(r["ask"])
    return pin(raw)


def changed(i,j,rows,arm):
    assert arm in ARMS and len(rows)==N
    if j%8 or arm=="game":return rows
    assert all(t[1][2]==c.CANCEL for t in rows[:4])
    # The final question names the opposite object. The twin has the same account.
    n=j//8-1
    base=2*(n%2)
    before=list(rows)
    assert before[base][0]==before[base+1][0]
    for bit in range(2):
        pos=base+bit
        start,second,end=before[pos]
        u=second[0]
        stop,=[z for z in game.NEG if u.endswith(z)]
        take,=[z for z in game.REQUEST if z.split("@")[0]in u]
        short=u[u.index(take.split("@")[0]):]
        assert any(short.endswith(z+stop)for z in game.WRITE)
        if arm=="short":line=short
        else:
            obj=before[base+1-bit][-1][3][0]
            assert obj in start[0] and obj!=end[3][0] and obj in ITEMS
            pair,_=ITEMS[obj]
            which=(n+bit+i)%2
            a,b=SET[pair][which],SET[pair][which^1]
            frame=q.REQUEST[(n+i)%len(q.REQUEST)]
            assert a.acts[ITEMS[obj][1]] and a.goal!=b.goal
            line=frame.replace("~",obj).replace("@",a.goal).replace("%",b.goal)+stop
        assert line!=u and line.endswith(stop) and len(pattern.findall(line))<=52
        rows[pos]=(start,(line,*second[1:]),end)
    return rows


def pairs(i,j,lex,arm):
    batch,original,size=q.training(i,j,lex,"aligned")
    edited=changed(i,j,list(batch),arm)
    g=[]
    for n,row in enumerate(edited):
        if row==batch[n]:g.append(original[n]);continue
        assert n<4 and row[0]==batch[n][0] and row[2:]==batch[n][2:]
        assert row[1][1:]==batch[n][1][1:] and row[1][2]==c.CANCEL
        r=lex.package(row)
        assert len(r[0])<=size
        def labels(x):
            return [(y,t,k)for y,t,k in zip(*x[1:])if y!=-100]
        assert labels(r)==labels(original[n])
        g.append(r)
    return edited,g,size


def audit(i,lex):
    prompts={u["ask"]for p in PANELS for u in play(p)}
    deny={u["start"]for p in PANELS for u in play(p)}
    results={}
    for arm in ARMS:
        n=Counter()
        receipts=[]
        for j in range(1,STEPS+1):
            batch,bits,size=pairs(i,j,lex,arm)
            assert len(batch)==len(bits)==N and size%32==0
            n["ticks"]+=size*N
            receipts.append(dict(samples=[pin(batch),*(pin(v)for v in bits)]))
            for k,(seq,(x,y,g,h))in enumerate(zip(batch,bits,strict=True)):
                n["live"]+=len(x);n["pieces"]+=sum(t>=0 for t in y)
                if k>=4:continue
                assert seq[0][0]not in deny
                turn=seq[1]
                if turn[2]==c.CANCEL:
                    assert j%8==0 and turn[0]not in prompts
                    stop,=[v for v in game.NEG if turn[0].endswith(v)]
                    n["s"+str(game.NEG.index(stop))]+=1
                    n["quiet"]+=1
                    n["new"]+=int(not turn[0].startswith(game.LINES))
                if q.extra(j)and k in (2,3):
                    n["ordinary"]+=sum(t>=0 and p==1 for t,p in zip(y,h,strict=True))
                    n["story"]+=1
                else:n["game"]+=int(turn[2]==c.TALE)
        assert (n["game"],n["story"],n["quiet"])==(1280,480,320)
        assert n["new"]==(0 if arm=="game"else 160)
        results[arm]=(course(receipts),*(n[z]for z in ("ticks","live","pieces","ordinary","s0","s1","s2")))
        print("TACET",i,arm,results[arm],flush=True)
    assert len({(r[1],*r[3:])for r in results.values()})==1
    return results


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in (1,2,3):
        lex=Lexicon(Path(sys.argv[1]),i)
        print("TACET deck",exam(lex),flush=True)
        audit(i,lex)
