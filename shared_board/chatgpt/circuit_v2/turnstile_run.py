"""TURNSTILE. Replay frozen three-way neural decisions with NumPy on CPU only."""
from hashlib import sha256
from functools import lru_cache
import json,sys,os
from pathlib import Path
from time import monotonic
from shutil import disk_usage
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnstile_cases as data
from turnstile_cases import sign,terms,TESTS,MODEL,FAMILY

TRIAL="f35b92c697a36055bb2f1bf08152c281eea80bc29b1817dd18bcfbe84083826f"
SAMPLE=2875
CHUNK=128
PRIORITY=np.random.default_rng(621749).permutation(512)


def site(h,i):return h/f"v2turnstile{i}"


def digest(path):return sha256(path.read_bytes()).hexdigest()


def files():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in ("turnstile_cases",
                 "turnstile_run","mandate_cases","mandater_cases","storymark_cases",
                 "storymarkr_cases","towline_cases","storymark_cell","mandate_cell","secondpost_cell")}


def get(path):return json.loads(path.read_bytes())


@lru_cache(maxsize=12000)
def channel(w):
    return sha256(w.encode("ascii")).digest()[0]+256*int("/"in w)


def support(text):
    vs={t for s in text for x in terms(s)for t in x}
    return vs,{channel(v)for v in vs}


def source(h,i,m,f,test):
    root=h/f"v2{m}{i}"
    receipt=get(root/"repeat.json")["proof"]
    assert get(root/"fit.json")["proof"]==receipt
    assert receipt["seed"]==i
    assert all(digest(Path(__file__).with_name(j+".py"))==v for j,v in receipt["files"].items())
    if m=="mandater":
        actor="ordered"if f=="rc"else f
        z=receipt["runs"][actor]
        filename=root/(actor+"_test.json")
        assert digest(filename)==z["report"]
        run=get(filename)
        scores=run["predictions"]["forward"]["prob"]+run["cross"]["revised"]["full"]["prob"]
        expected=run["predictions"]["forward"]["chosen"]+run["cross"]["revised"]["full"]["chosen"]
        pre=range(5032)
        assert receipt["course"]==test
    else:
        actor=f
        z=receipt["models"][f]
        start=h/f"v2storymarkr{i}"
        revised=get(start/"repeat.json")["proof"]
        assert get(start/"fit.json")["proof"]==revised
        filename=start/(f+"_read.json")
        assert digest(filename)==revised["models"][f]["result"]
        run=get(filename)["current" if m=="storymarkr"else "earlier"]
        scores=run["scores"]
        expected=run["word"]
        pre=range(2864,2984)
        assert receipt["study"]==test
    path=root/(actor+".f32")
    assert digest(path)==z["after"]
    raw=np.frombuffer(path.read_bytes(),"<f4")
    assert len(raw)==z["n"]
    return raw,np.array(pre),np.array(scores),np.array(expected),dict(owner=z["after"],
             parent=digest(root/"repeat.json"),report=digest(filename),count=z["n"],labels=test)


def constants(weights,gru,ordered):
    pos=0
    def take(*shape):
        nonlocal pos
        n=int(np.prod(shape))
        pos+=n
        return weights[pos-n:pos].reshape(shape)
    w=take(48,512)
    if gru:g=take(48,16)
    b=take(48)
    extra=(g,take(48))if gru else None
    a,d=take(3,16 if gru else 24),take(3)
    assert len(weights)-pos==(0 if ordered else 132*13)
    return w,b,extra,a,d


def logistic(a):return 1./(1.+np.exp(-a))


def predict(x,trained):
    w,b,recur,a,d=trained
    z=np.zeros((len(x),a.shape[1]),"f4")
    for block in x.transpose(1,0,2):
        hidden=block @ w.T+b
        if recur is not None:
            g,bias=recur
            p,q,r=np.split(hidden,3,1)
            s,t,u=np.split(z @ g.T+bias,3,1)
            keep=logistic(q+t)
            current=np.tanh(r+logistic(p+s)*u)
            y=(1.-keep)*current+keep*z
        else:
            voltage,rail=np.split(hidden,2,1)
            y=z+logistic(voltage)*(np.tanh(rail)-z)
        if x.shape[1]==1:z=y
        else:z=np.where(block.any(-1)[:,None],y,z)
    logits=z @ a.T+d
    p=np.exp(logits-logits.max(axis=1,keepdims=True))
    out=p/p.sum(axis=1,keepdims=True)
    assert np.isfinite(out).all()
    return out


def states(lines,known,ordered):
    exact,channels=known
    n=len(lines)
    base=np.zeros((5,n,10 if ordered else 1,512),dtype=np.float32)
    for j,line in enumerate(lines):
        clauses=list(terms(line))
        if not ordered:clauses=[set.union(*clauses)]
        for k,group in enumerate(clauses):
            # Keep a contact when any supported word still excites it.
            raw={channel(v)for v in group}
            seen={channel(v)for v in group if v in exact}
            novel=raw-channels
            alias=raw-seen-novel
            remove=sorted(raw,key=PRIORITY.__getitem__)[:len(raw)-len(seen)]
            for method,on in enumerate((raw,seen,raw-novel,raw-alias,raw-set(remove))):
                if on:base[method,j,k,list(on)]=1.
    if not ordered:assert base.shape[2]==1
    counts=base.sum(axis=(2,3)).astype(np.int32)
    assert np.array_equal(counts[1],counts[4])
    assert np.array_equal(counts[0]+counts[1],counts[2]+counts[3])
    return base


def isolated(text,known,trained,ordered):
    obs=states([text],known,ordered)
    ix=np.argwhere(obs[0,0])
    x=np.repeat(obs[0],len(ix),axis=0)
    x[np.arange(len(ix)),ix[:,0],ix[:,1]]=0.
    y=predict(x,trained)
    return [[int(t),int(k),int(not obs[1,0,t,k]),int(not obs[3,0,t,k]),*row.tolist()]
                  for (t,k),row in zip(ix,y,strict=True)]


def trial(h,i,m,decks,rev):
    begin=monotonic()
    text,stamp=data.practice(i,m)
    supported=support(text)
    ordered=m=="mandater"
    active={}
    settings={}
    references={}
    signals={}
    pick=decks[SAMPLE][3]
    for a in FAMILY:
        raw,which,scores,answers,cfg=source(h,i,m,a,stamp)
        active[a]=constants(raw,a=="gru",ordered)
        settings[a]=cfg
        references[a]=(which,scores,answers)
        signals[a]=isolated(pick,supported,active[a],ordered)
    n=len(decks)
    removed=np.empty((n,3),dtype=np.int32)
    outcomes={a:np.empty((n,len(TESTS),3),dtype="f4")for a in FAMILY}
    blocks=range(0,n,CHUNK)
    for j in reversed(blocks)if rev else blocks:
        batch=decks[j:j+CHUNK]
        x=states([z[3]for z in batch],supported,ordered)
        count=x.sum(axis=(2,3))
        removed[j:j+len(batch)]=np.stack((count[0],count[0]-count[2],count[0]-count[3]),axis=1)
        for a in FAMILY:
            for k,x0 in enumerate(x):
                outcomes[a][j:j+len(batch),k]=predict(x0,active[a])
    for a,t in outcomes.items():
        ix,want,answer=references[a]
        first=t[ix,0]
        err=float(np.abs(want-first).max())
        different=int((first.argmax(axis=-1)!=answer).sum())
        print("TURNSTILE",i,m,a,len(want),err,different,round(monotonic()-begin,2),flush=True)
        assert different==0 and err<2.e-5
        settings[a].update(n=len(want),difference=err)
    return dict(seed=i,source=m,code=files(),cards=TRIAL,settings=settings,isolated=signals,
                support=sign(sorted(supported[0])),terms=len(supported[0]),channels=len(supported[1]),
                numpy=np.__version__,removed=removed.tolist(),responses={k:v.tolist()for k,v in outcomes.items()})


def run(h,i,mode):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    assert i in (1,2,3)and mode in ("check","exam","replay")
    root=site(h,i)
    assert disk_usage(h).free>17*2**30
    deck=data.plans()
    assert sign(deck)==TRIAL
    if mode!="check":root.mkdir(exist_ok=True)
    rev=mode=="replay"
    for m in (MODEL[::-1]if rev else MODEL):
        start=monotonic()
        proof=trial(h,i,m,deck,rev)
        if mode=="check":continue
        path=root/(m+"_"+mode+".json")
        result=proof
        if rev:
            source=root/(m+"_exam.json")
            assert get(source)["proof"]==proof
            result=dict(stamp=sign(proof),exam=digest(source))
        if path.exists():assert get(path)["proof"]==result
        else:
            with path.open("x",encoding="utf8")as stream:
                json.dump(dict(proof=result,seconds=monotonic()-start),stream,allow_nan=False,separators=(",",":"))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
