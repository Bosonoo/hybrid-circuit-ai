"""WAYBILL. Match position, label and event budgets for direct language practice."""
from pathlib import Path
import sys,json,random,shutil
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worldschool_balance as b
import waybill_cases as c

DECK="039be6a31c2a55f5be93edf840d340936256c6b7abcf6d548a89f5857eff9a7e"


def root(home,i):
    assert i in (1,2,3)and not any((x/".git").exists()for x in (home,*home.parents))
    return home/f"v2waybill{i}"


def material():
    return {name:b.digest(Path(__file__).with_name(name+".py")) for name in
            ("waybill_cases","waybill_deck","worldschool_balance","worldschool_material")}


def old(home,i):
    data=home/f"v2worldschool{i}"/"varied"
    course=json.loads((data/"course.json").read_bytes())
    assert course["arm"]=="varied" and course["seed"]==i and course["alphabet"]==b.ALPHABET
    for f,sha in course["data"].items():assert b.digest(data/f)==sha
    expected=json.loads((data/"labels.json").read_bytes())["old"]
    assert b.seal(expected)==course["old"]
    left,right=[np.fromfile(data/(s+".i16"),dtype="<i2").reshape(1000,12,256)for s in "xy"]
    # Recreate the pair names and verify the exact original lanes, including masks.
    ids=b.encoder(home)
    x=np.zeros((1000,2,256),dtype="<i2")
    y=np.full_like(x,-100)
    for block in range(10):
        rng=random.Random(b.m.SALT+701*i+block)
        perm=random.Random(b.m.SALT+917*i+block).sample(range(100),100)
        pairs=[b.m.common(rng,j)for j in range(100)]
        for v,j in enumerate(perm):
            t=block*100+v
            assert b.seal(sorted(pairs[j]))==expected[t][0]
            used=set()
            for h,row in enumerate(pairs[j]):
                a,z,n=b.dialogue(row,ids)
                x[t,h,:len(a)]=a
                y[t,h,:len(z)]=z
                found=np.flatnonzero(((left[t]==x[t,h])&(right[t]==y[t,h])).all(-1))
                index=next(k for k in found if k not in used)
                used.add(index)
            assert len(used)==2
    return x,y,course["old"]


def save(file,data):
    if file.exists():assert b.digest(file)==b.dh(data)
    else:
        with file.open("xb")as f:f.write(data)
        assert b.digest(file)==b.dh(data)


def build(home,i):
    where=root(home,i)
    where.mkdir(exist_ok=True)
    assert shutil.disk_usage(home).free>17*2**30
    ox,oy,prior=old(home,i)
    deck=c.issue()
    assert c.seal(deck)==DECK and len({c.storytext(k)for k in deck})==len(deck)==1008
    ids=b.encoder(home)
    assert all(len(ids(x))==1 for x in c.ROLES)
    held={c.seal(e["events"])for e in deck}
    x=np.zeros((2,1000,12,256),dtype="<i2")
    y=np.full_like(x[0],-100)
    x[:,:,10:]=ox
    y[:,10:]=oy
    positions=[]
    blanks=Counter()
    counts=Counter()
    labels=[]
    longest=0
    seen=set()
    story=set()
    for n,batch in enumerate(c.practice(i,held)):
        pos=0
        assert len(batch)==10 and sum(q[-1]for q in batch)==4
        for k,item in enumerate(batch):
            start,seq,obj,thing,v,modes,qs,writing=item
            names=set(u for a,b0,_ in seq for u in (a,b0))
            assert tuple(sorted(names))in {tuple(sorted(p))for p in c.COMMON}
            assert c.seal(seq)not in held and all(c.seal(seq[j:j+2])not in held for j in (0,2,4))
            truth=c.independent(names,seq)[start]
            assert truth==c.owner(start,seq)
            aa,bb=[c.script(item,mode,ids)for mode in c.MODES]
            left,t,markers=aa
            right,u,other=bb
            assert len(left)==len(right)and markers==other and u==t
            assert all(z==w for z,w in zip(left[:markers[0]+2],right[:markers[0]+2]))
            assert left[markers[-1]:]==right[markers[-1]:]
            assert u[markers[0]]==ids(c.owner(start,seq[:2]))[0] and u[markers[1]]==ids(c.owner(start,seq[:4]))[0]
            assert tuple(u[j] for j in range(markers[-1],len(left)-1))==(*ids(c.prose(truth,obj,thing,v)if writing else truth),3)
            for arm,inp in enumerate((left,right)):
                x[arm,n,k,:len(inp)]=inp
            for j,val in u.items():y[n,k,j]=val
            assert int((y[n,k]>=0).sum())==len(u)
            seen.add((start,c.seal(seq)))
            if writing:story.add(c.tidy(c.prose(truth,obj,thing,v)))
            blanks.update(["real"if s[2]else"possible"for s in seq])
            counts[truth]+=1
            pos+=len(left)
            longest=max(longest,len(left))
        positions.append(pos)
        labels.append(int((y[n,:10]>=0).sum()))
    assert len(labels)==1000 and sum(blanks.values())==60000
    assert np.all((x[:,:,:,0]==0)&(x[:,:,:,1]==1))and np.all((y>=0).any(2))
    assert (x[0,:,10:]==x[1,:,10:]).all()
    assert int((x[0]==0).sum()-(x[1]==0).sum())==20000
    arrays={"short.i16":x[0].tobytes(),"linked.i16":x[1].tobytes(),"targets.i16":y.tobytes()}
    for q,a in arrays.items():save(where/q,a)
    record=dict(seed=i,code=material(),deck=DECK,old=prior,alphabet=b.ALPHABET,names=dict(counts),
                data={q:b.dh(a)for q,a in arrays.items()},**dict(blanks),unique=len(seen),paragraphs=len(story),
                active=sum(positions),longest=longest,rehearsal=int(oy.size-(oy==-100).sum()),
                labels=sum(labels),sizes=labels,copies=sorted(b.seal(k)for k in story),input=b.seal(positions))
    save(where/"plan.json",json.dumps(record,sort_keys=True,separators=(",",":")).encode())
    print("WAYBILL",i,sum(positions),longest,sum(labels),len(seen),len(story),b.seal(record),flush=True)


def load(home,i,arm):
    assert arm in c.MODES
    where=root(home,i)
    f=where/"plan.json"
    v=json.loads(f.read_bytes())
    assert v["seed"]==i and v["deck"]==DECK==c.seal(c.issue())
    assert v["code"]==material()and v["alphabet"]==b.ALPHABET
    for k,h in v["data"].items():assert b.digest(where/k)==h
    x,y=[np.fromfile(where/(n+".i16"),dtype="<i2").reshape(1000,12,256)for n in (arm,"targets")]
    assert (y[:,:10]>=0).sum(axis=(1,2)).tolist()==v["sizes"]and min(v["sizes"])>0
    return v,x,y


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in map(int,sys.argv[2:]):build(Path(sys.argv[1]),i)
