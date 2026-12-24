"""BLUELEAF. Complete final-turn supervision across arbitrary window boundaries.

Canonical rows remain on the private disk. Keep one small placement table per
seed. All offsets refer to the pinned release. No history text is replayed at
inference by this module.
"""
from pathlib import Path
import hashlib
import json
import random
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_cases as cases
import blueleaf_pages as pages
from blueleaf_pages import src
N=10
T=256
START=6755101
DECK="cff2dd228ab4dfaa0bf6d80e2c89703cc9cffb175b485874f773b425ac792b82"
PROTECTED="d466e687d04b70f055638707b7d11ba3606a2363eecdfb6af16ee5fdd0b2a00c"
FILES=tuple(src.FILES)


def seal(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def read(root,split):
    d=pages.rootdir(root,split)
    m=pages.manifest(root,split)
    return m,pages.records(d),pages.bank(d)


def protected():
    prompts=cases.exclude()
    assert cases.digest(cases.dataset())==DECK and cases.digest(sorted(prompts))==PROTECTED
    return prompts


def overlap(row,bank,t,prompts):
    start,n=map(int,row[1:3])
    seq=bank[start:start+n]
    assert seq[0]==0 and seq[-1]==3
    begins=np.flatnonzero(seq==1)+1
    stops=np.flatnonzero(seq==3)[::2]
    assert len(begins)==len(stops)==row[4]
    # No answer or later turn is converted to a model hint.
    for l,r in zip(begins,stops,strict=True):
        key=cases.normalized(t.decode((seq[l:r]-8).tolist()))
        if key in prompts:return True
    return False


def index(root,home,split):
    target=pages.rootdir(root,split)/"selection.json"
    if target.exists():
        proofs(root,split)
        return
    m,rows,bank=read(root,split)
    prior=set()
    if split=="chat":
        prev=pages.rootdir(root,FILES[0])
        pages.manifest(root,FILES[0])
        prior={tuple(map(int,k))for k in pages.records(prev)[:,8:10]}
    tokenizer,_=pages.gate(home)
    banned=protected()
    train=[]
    dev={}
    sealed=[]
    collisions=duplicates=0
    for idx,row in enumerate(rows):
        f=np.asarray(row[6:8],dtype="<u8").tobytes()
        assert int(row[5])==pages.portion(f)
        if tuple(map(int,row[8:10])) in prior:
            duplicates+=1
            continue
        if row[5]==2:
            sealed.append(idx)
            continue
        if overlap(row,bank,tokenizer,banned):
            collisions+=1
            continue
        if row[5]==1:
            dev.setdefault(f,idx)
        else:train.append(idx)
    ranked=sorted(dev,key=lambda f:hashlib.sha256(b"development/"+f).digest())
    chosen=[dev[k]for k in ranked[:192]]
    assert len(chosen)==192 and len(train)>1000
    bench=set(rows[k,6:8].tobytes()for k in chosen+sealed)
    assert not any(rows[k,6:8].tobytes() in bench for k in train)
    keep=rows[train]
    counts=dict(excluded_prompts=collisions,other_file=duplicates,train=len(train),
                eligible=len(rows),dev=len(rows)-len(train)-len(sealed)-duplicates-collisions,
                dev_families=len(ranked),dev_used=len(chosen),sealed=len(sealed),
                active=int(keep[:,2].sum()),labels=int((keep[:,2]-keep[:,3]-1).sum()),
                multiple_turns=int((keep[:,4]>1).sum()),windows=int((keep[:,2]>T).sum()))
    assert counts["dev"]>=192
    record=dict(train=train,dev=chosen,proof=seal(m),hidden=seal(sealed),
                decks=[DECK,PROTECTED],counts=counts,revision=src.REV,script=src.digest(Path(__file__)))
    src.saved(target,record)
    print("selection",split,counts,src.digest(target),flush=True)


def proofs(root,split):
    d=pages.rootdir(root,split)
    selection=src.release(d/"selection.json")
    assert selection["proof"]==seal(src.release(d/"ready.json"))
    assert selection["script"]==src.digest(Path(__file__))
    assert selection["decks"]==[DECK,PROTECTED]
    return selection


def distribute(records,ids,n=N):
    lanes=[[] for _ in range(n)]
    ends=[0]*n
    for ix in ids:
        lane=min(range(n),key=ends.__getitem__)
        lanes[lane].append(ix)
        ends[lane]+=int(records[ix,2])
    return lanes,ends


def schedule(root,split,seed):
    assert seed in (1,2,3)
    d=pages.rootdir(root,split)
    selection=proofs(root,split)
    bag=selection["train"].copy()
    rng=random.Random(START+seed+1000*FILES.index(split))
    rng.shuffle(bag)
    rows=pages.records(d)
    lanes,ends=distribute(rows,bag)
    assert sorted(v for s in lanes for v in s)==selection["train"]
    assert sum(ends)==selection["counts"]["active"]
    assert max(ends)-min(ends)<=int(rows[:,2].max())
    plan=dict(course=src.digest(d/"selection.json"),seed=seed,split=split,
              lanes=lanes,ends=ends,span=T,width=N,windows=(max(ends)+T-1)//T)
    path=d/f"lanes{seed}.json"
    if not path.is_file():src.saved(path,plan)
    assert plan==src.release(path)
    return plan


class Stream:
    def __init__(self,bank,rows,lanes):
        self.bank=bank
        self.rows=rows
        self.plans=[rows[l][:,:6].astype(np.int64)for l in lanes]
        self.ends=[r[:,2].cumsum()for r in self.plans]
        self.n=len(lanes)
        self.length=max(int(z[-1]) for z in self.ends)
        self.windows=(self.length+T-1)//T

    def summary(self,cut):
        """Finished source visits up to a half-open input offset."""
        return [int(np.searchsorted(e,cut,side="right"))for e in self.ends]

    def batch(self,start,count):
        """Only the chunk scheduler sees offsets. No objective or target ID in x."""
        assert 0<=start and 0<count and start+count<=self.windows
        lo=start*T
        hi=(start+count)*T
        x=np.zeros((self.n,hi-lo),dtype="<i2")
        y=np.full_like(x,-100)
        before=self.summary(lo)
        after=self.summary(hi)
        for lane,records in enumerate(self.plans):
            ends=self.ends[lane]
            for z in range(before[lane],min(after[lane]+1,len(records))):
                _,pos,n,marker,_,_=records[z]
                a=ends[z]-n
                l=max(lo-a,0)
                r=min(hi-a,n)
                if r<=l:continue
                begin=pos+l
                end=pos+r
                assert self.bank[pos]==0 and self.bank[pos+marker]==2 and self.bank[pos+n-1]==3
                x[lane,a+l-lo:a+r-lo]=self.bank[begin:end]
                u=max(marker,l)
                v=min(n-1,r)
                if u<v:y[lane,a+u-lo:a+v-lo]=self.bank[pos+u+1:pos+v+1]
        def view(a):
            return a.reshape(self.n,count,T).transpose(1,0,2).copy()
        return view(x),view(y)

    def verify(self):
        """Full independent forward reconstruction and supervision check."""
        complete=starts=labels=active=split_labels=0
        digest=hashlib.sha256()
        for r in self.plans:
            assert np.all(r[:,2]>r[:,3]+1)
            assert (r[:,3]>=3).all()
            assert (r[:,5]==0).all()
        for j in range(0,self.windows,192):
            n=min(192,self.windows-j)
            a,b=self.batch(j,n)
            if j==0:
                assert (a[0,:,0]==0).all()
                assert (a[0,:,1]==1).all()
            x=a.transpose(1,0,2).reshape(self.n,-1)
            y=b.transpose(1,0,2).reshape(self.n,-1)
            digest.update(a.tobytes())
            digest.update(b.tobytes())
            assert ((y==-100)|(y==3)|((y>=8)&(y<4096))).all()
            hit=y[:,:-1]!=-100
            assert np.array_equal(y[:,:-1][hit],x[:,1:][hit])
            if j+n<self.windows:
                after=self.batch(j+n,1)[0][0,:,0]
                test=y[:,-1]!=-100
                assert np.array_equal(after[test],y[:,-1][test])
            split_labels+=int((b[:,:,-1]!=-100).sum())
            for lane,r in enumerate(self.plans):
                end=self.ends[lane]
                first=int(np.searchsorted(end,j*T,side="right"))
                last=int(np.searchsorted(end,(j+n)*T,side="right"))
                for k in range(first,min(last+1,len(r))):
                    _,p,length,marker,turns,fold=r[k]
                    u=int(end[k]-length-j*T)
                    l=max(0,-u)
                    v=min(length,n*T-u)
                    if v<=l:continue
                    q=self.bank[p:p+length]
                    assert np.array_equal(q[l:v],x[lane,l+u:v+u])
                    if not l:
                        assert int((q==0).sum())==1 and q[0]==0 and q[1]==1
                        assert int((q==2).sum())==turns
                        assert np.flatnonzero(q==2)[-1]==marker
                        assert q[-1]==3 and (q[marker+1:-1]>=8).all()
                        starts+=1
                    complete+=int(v==length)
                    z=np.arange(l,v)
                    assert np.array_equal(y[lane,l+u:v+u]!=-100,(z>=marker)&(z<length-1))
                    active+=v-l
            labels+=int((b!=-100).sum())
        assert starts==complete==sum(map(len,self.plans))
        return dict(visits=complete,active=int(active),labels=labels,cross=split_labels,
                    digest=digest.hexdigest(),windows=self.windows)


def course(root,split,seed,check=False):
    d=pages.rootdir(root,split)
    plan=schedule(root,split,seed)
    stream=Stream(pages.bank(d),pages.records(d),plan["lanes"])
    output=d/f"stream{seed}.json"
    if check:
        stats=stream.verify()
        counts=proofs(root,split)["counts"]
        assert stats["active"]==counts["active"] and stats["labels"]==counts["labels"]
        assert stats["cross"]>0 and counts["train"]==stats["visits"]
        record=dict(summary=stats,layout=seal(plan))
        if not output.exists():src.saved(output,record)
        assert src.release(output)==record
        print("full audit",seed,split,stats,flush=True)
    result=src.release(output)
    assert result["layout"]==seal(plan)
    return stream,result


def fixture():
    """Fragments, empty suffix, skipped earlier assistant and marker at last position."""
    rows=[]
    bank=[]
    allx=[]
    ally=[]
    for i,(a,z)in enumerate(((252,9),(4,795),(6,250),(2,1),(520,15),(10,1300))):
        x=[0,1]+[11]*a+[3,2]
        n=1
        if i%2:
            x.extend([10,10,10,3,1,14,14,3,2])
            n+=1
        k=len(x)-1
        y=[-100]*k+[12]*z+[3,-100]
        x.extend([12]*z+[3])
        rows.append([i,len(bank),len(x),k,n,0])
        allx.append(x)
        ally.append(y)
        bank.extend(x)
    order=[[0,4,3],[1,2,5]]
    s=Stream(np.array(bank),np.array(rows),order)
    stats=s.verify()
    assert stats["cross"]>=4 and stats["visits"]==6
    whole=s.batch(0,s.windows)
    for j,v in enumerate((allx,ally)):
        full=whole[j].transpose(1,0,2).reshape(2,-1)
        for i,l in enumerate(order):
            ref=sum((v[k]for k in l),[])
            assert full[i,:len(ref)].tolist()==ref
            assert set(full[i,len(ref):]).issubset({-100 if j else 0})
        assert all(np.array_equal(s.batch(k,1)[j][0],whole[j][k])for k in range(s.windows))
    assert whole[1][0,0,-1]==12
    print("fixture",stats)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    fixture()
    if len(sys.argv)>1:
        p,h,k=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
        assert k in FILES
        index(p,h,k)
        for i in (1,2,3):course(p,k,i,True)
