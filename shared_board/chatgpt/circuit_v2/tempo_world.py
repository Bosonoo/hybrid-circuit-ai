"""Same BEAT practice events, with counterbalanced start positions."""
import numpy as np
import beat_world as b
import chime_world as w
import headroom as h
import offgrid as o


MIX=21270137
TEST=21290009


def practice(seed,step):
    z=b.practice(seed,step,True)
    rng=np.random.default_rng(MIX+7937*seed+step)
    invert=rng.permutation(len(z.x))[:len(z.x)//2]
    start=z.starts.copy()
    start[invert]=start[invert,::-1]
    dt=np.diff(z.ms,axis=1,prepend=-20)
    flashes,moves,noise=z.x[:,:,5:].numpy().transpose(2,0,1)
    return b.data(dt,start,z.digits,flashes,moves,noise)


def fresh(clock,reverse):
    gap=int(clock[:2])
    count=5000//gap
    dt=np.full((o.N,count+1),gap,dtype=np.int64)
    dt[:,0]=20
    values=np.zeros((o.N,2),dtype=np.int64)
    when=np.zeros_like(values)
    flashes=np.zeros_like(dt)
    displacement=np.zeros_like(dt)
    noise=np.empty_like(dt,dtype=np.float32)
    for i in range(o.N):
        if clock.endswith("uneven"):
            g=np.random.default_rng(TEST+gap*200+i)
            delta=3 if gap==10 else 13
            group=g.integers(-delta,delta+1,count//2)
            dt[i,1:]+=g.permutation(np.r_[group,-group])
        time=dt[i].cumsum()-20
        assert time[-1]==5000
        rng=np.random.default_rng(TEST+i)
        values[i]=rng.integers(43,360,2)*5+rng.integers(1,5,2)
        start=int(np.searchsorted(time,rng.integers(180,431)))
        offset=int(np.searchsorted(time,time[start]+rng.integers(75,436)))
        when[i]=(offset,start) if reverse else (start,offset)
        noise[i]=rng.uniform(-.5,.5,5001)[time]
        event=0
        while True:
            event+=int(rng.integers(66,241))
            if event>5000:
                break
            j=int(np.searchsorted(time,event))
            flashes[i,j]=rng.integers(0,2)
            displacement[i,j]=rng.integers(-1,2)
    assert len(set(map(tuple,values)))==o.N
    return b.data(dt,when,values/200.,flashes,displacement,noise)


def tests():
    for group in w.GROUPS:
        for clock in b.SCHEDULES:
            yield "chime",group,clock,w.deck(group,clock)
    for group in o.ORDERS:
        for clock in o.CLOCKS:
            yield "offgrid",group,clock,o.deck(clock,group)
    for group in ("ordinary","reversed"):
        for clock in h.EXTRA:
            yield "long",group,clock,h.stretch(clock,group)
            yield "fresh",group,clock,fresh(clock,group=="reversed")
