"""Controls on the same streams as BEAT plus new, longer event requests."""
import numpy as np
import beat_world as b


EXTEND=21071059
JITTER=21081071
GROUPS=("normal","reversed","extended")


def clock(schedule):
    if schedule in ("10ms","20ms","25ms"):
        return b.schedule(schedule)
    count=int(schedule[-1])
    rng=np.random.default_rng(JITTER+count)
    lengths=[]
    for _ in range(30):
        n=int(rng.integers(3,count+1))
        lengths.extend(5+rng.multinomial(100-5*n,np.ones(n)/n))
    return np.asarray(lengths)


def extended():
    # 54 mixed pairs. Another 18 both long, at two offsets.
    cases=[]
    for a in (10,11,12):
        for k in range(1,10):
            cases.extend(((a,k,100*(1+(a+k)%4)),(k,a,100*(1+(a+2*k)%4))))
    cases.extend((a,k,offset) for a in (10,11,12) for k in (10,11,12) for offset in (100,400))
    assert len(set(cases))==len(cases)==72
    return cases


def deck(group,schedule):
    assert group in GROUPS and schedule in b.SCHEDULES
    if group!="extended":
        return b.test(schedule,group=="reversed")
    cases=extended()
    dt=np.r_[20,clock(schedule)]
    ms=dt.cumsum()-20
    assert ms[-1]==3000
    dims=(len(cases),len(ms))
    cue=np.zeros((len(cases),2),int)
    moves=np.zeros(dims,int)
    light=np.zeros(dims,int)
    noise=np.zeros(dims,np.float32)
    for j,(a,k,lag) in enumerate(cases):
        cue[j,1]=int(np.searchsorted(ms,lag))
        assert ms[cue[j,1]]==lag
        rng=np.random.default_rng(EXTEND+j)
        event=0
        while True:
            event+=int(rng.integers(66,241))
            if event>ms[-1]:
                break
            step=np.searchsorted(ms,event)
            light[j,step]=int(rng.random()<.55)
            moves[j,step]=rng.choice((-1,0,1))
        noise[j]=rng.uniform(-.5,.5,3001)[ms]
    return b.data(np.tile(dt,(len(cases),1)),cue,np.asarray(cases)[:,:2],light,moves,noise)


def counts(rows):
    marks=b.grades(rows)
    marks["complete"]=bool(marks["passed"] and 5*marks["both"]>=4*marks["n"])
    marks["both_exact"]=sum(r["offsets"]==[0,0] for r in rows)
    return marks
