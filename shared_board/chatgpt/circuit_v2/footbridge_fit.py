"""FOOTBRIDGE. A small closed-form teaching diagnostic, never called by inference.
Only needs NumPy. One vocabulary contact against all others. No routes, labels
for answers, histories, station positions in a question, or test scores.
"""
import numpy as np

ARMS=("mapped","rotated","average")
TARGETS=23
N=32
D=128
INPUTS=4096
HIDDEN=640
COUNT=N*(D+1+HIDDEN)


def columns(states):
    rows,d=states.shape
    assert (rows,d)==(TARGETS,D)
    residual=states.copy()
    pivots=[]
    for j in range(rows):
        lengths=np.linalg.norm(residual,axis=0)
        lengths[pivots]=-1.
        k=int(lengths.argmax())
        if lengths[k]<=1.e-12:raise ValueError("dependent writing contacts")
        unit=residual[:,k]/lengths[k]
        residual-=np.outer(unit,unit@residual)
        pivots.append(k)
    energy=states.var(0)
    energy[pivots]=-1.
    pivots+=np.argsort(-energy,kind="stable")[:N-rows].tolist()
    assert len(set(pivots))==N
    return pivots


def trigger(X,contact):
    """Positive cell vs every other type. No token tests in the fitted policy."""
    example=X[contact]
    other=np.delete(X,contact,axis=0)
    mean=other.mean(axis=0)
    C=other-mean
    initial=np.linalg.solve(C.T@C/len(other)+.001*np.eye(D),example-mean)
    direction=initial.copy()
    A=example-other
    steps=0
    while steps<2048:
        margins=A@direction
        j=int(margins.argmin())
        if margins[j]>=1.:break
        den=A[j]@A[j]
        if den==0.:raise ValueError("exact input collision")
        direction+=(1.-margins[j])*A[j]/den
        steps+=1
    span=(A@direction).min()
    if not span>1.e-9:raise ValueError("unresolved input")
    direction*=24./span
    bias=12.-example@direction
    clipped=direction.astype(np.float32)
    offset=np.float32(bias)
    score=X.astype(np.float32)@clipped+offset
    margin=float(min(score[contact],-np.delete(score,contact).max()))
    assert margin>10. and np.isfinite(score).all()
    return clipped,offset,steps,margin


def objective(delta,mode):
    assert mode in ARMS
    if mode=="average":return np.broadcast_to(delta.mean(0),delta.shape).copy()
    if mode=="rotated":return np.roll(delta,-1,axis=0)
    return delta.copy()


def teach(front,states,drive,contact,labels,mode):
    """Return original attention-row indices and modified coefficients only."""
    assert front.shape==(INPUTS,D) and states.shape==(TARGETS,D)
    assert drive.shape==(INPUTS,HIDDEN) and len(set(labels+[contact]))==TARGETS+1
    assert all(8<=x<INPUTS for x in [contact]+labels)
    assert all(np.isfinite(x).all()for x in (front,states,drive))and np.abs(states).max()<=1.
    x=states.astype(np.float64)
    cols=columns(x)
    W,b,n,m=trigger(front.astype(np.float64),contact)
    R=2.*x[:,cols]
    delta=drive[labels].astype(np.float64)-drive[contact].astype(np.float64)
    target=objective(delta,mode)
    solution,_,rank,s=np.linalg.lstsq(R,target,rcond=1.e-10)
    assert rank==TARGETS and s[0]/s[-1]<1.e6
    values=np.column_stack([np.tile(W,(N,1)),np.full(N,b),solution]).astype("<f4")
    assert values.size==COUNT and np.isfinite(values).all()and np.abs(values).max()<=1.e4
    error=float(np.abs(R.astype(np.float32)@values[:,-HIDDEN:]-target).max())
    assert error<.001
    return cols,values,dict(pivots=cols,rank=int(rank),condition=float(s[0]/s[-1]),steps=n,margin=m,
            error=error,absolute=float(np.abs(values).max()),peak_drive=float(np.abs(target).max()),
            original_rms=float(np.sqrt(np.square(delta).mean())),rms=float(np.sqrt(np.square(target).mean())))


def test():
    rng=np.random.default_rng(709111)
    front=rng.standard_normal((INPUTS,D),dtype=np.float32)
    x=.75*np.tanh(rng.standard_normal((TARGETS,D))).astype(np.float32)
    d=rng.standard_normal((INPUTS,HIDDEN),dtype=np.float32)
    k=3000
    labels=list(range(100,123))
    store=[]
    for a in ARMS:
        picked,v,meta=teach(front,x,d,k,labels,a)
        common=v[:,:D+1]
        assert v.shape==(N,D+1+HIDDEN)and meta["rank"]==TARGETS
        if store:assert picked==store[0][0]and np.array_equal(common,store[0][1])
        store.append((picked,common,v))
        signal=1+np.tanh(front@v[:,:D].T+v[:,D])
        assert np.count_nonzero(signal)==N and np.all(signal[k]==2.)
        now=(signal[k]*x[:,picked])@v[:,D+1:]
        assert np.allclose(now,objective(d[labels]-d[k],a),atol=1.e-4)
    for u,v in zip(store,store[1:]):assert not np.array_equal(u[2],v[2])
    front[12]=front[k]
    for func,args in [(trigger,(front.astype(float),k)),(columns,(np.zeros((TARGETS,D)),))]:
        try:func(*args)
        except ValueError:pass
        else:raise AssertionError("inseparable test passed")
    print("FOOTBRIDGE synthetic controls, rank and collision checked",COUNT)


if __name__=="__main__":test()
