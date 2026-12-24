"""WORLDSCHOOL. Whole twin histories only. Exact block budgets include stop tokens."""
import hashlib
import json
import random
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worldschool_material as m

ALPHABET="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
GOALS={"draft":(45600,23400),"parcel":(19600,2700),"verbs":(19800,2400),
       "intent":(18200,2000),"supply":(25000,4800)}
ARMS=("repeat","many","varied")
LIMIT=256
ROWS=12
BATCHES=1000
K=7


def dh(x):
    return hashlib.sha256(x).hexdigest()


def seal(x):
    return dh(json.dumps(x,separators=(",",":"),sort_keys=True).encode())


def digest(p):
    with p.open("rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()


def encoder(home):
    p=home/"v2books/edition1/alphabet.json"
    assert digest(p)==ALPHABET
    tok=Tokenizer.from_file(str(p))
    assert tok.get_vocab_size()==4088
    @lru_cache(maxsize=8192)
    def ids(s):
        v=tok.encode(s).ids
        assert tok.decode(v)==s
        return tuple(8+j for j in v)
    return ids


def dialogue(turns,ids,last=False):
    """Mask only from the assistant speaker marker through its final piece."""
    x=[0]
    t=[]
    for j,(a,b)in enumerate(turns):
        assert a
        x.extend((1,*ids(a),3,2))
        p=len(x)-1
        x.extend((*ids(b),3))
        if not last or j==len(turns)-1:t.append((p,len(x)-1))
    y=[-100]*len(x)
    for l,r in t:
        y[l:r]=x[l+1:r+1]
    assert x[-1]==3 and y[-2]==3 and y[-1]==-100
    assert all(v==-100 or v==3 or 8<=v<4096 for v in y)
    return x,y,sum(r-l for l,r in t)


def family(key,s):
    # A complete situation stays on one side, independently of speaking style.
    if key=="draft":return tuple(sorted(s[0])),tuple(sorted(s[1]))
    if key=="parcel":
        item,a,b,l,n,flip,_=s
        return item,sorted(zip((a,b),(n,l)if flip else (l,n)))
    if key=="verbs":return sorted(s[:2]),sorted(s[2:4])
    if key=="intent":
        a,b,obj,place,name,cancel,_=s
        return a,b if not cancel else "",obj,place,name
    if key=="supply":
        a,b,x,y,p,q,thing,*_=s
        return sorted(((a,x),(b,y))),sorted((p,q)),thing
    raise KeyError(key)


def reserved(key,s):
    return int(seal([key,family(key,s)])[:8],16)%10<2


def match(arr,goal,rng):
    """Pick one twin per slot. Two replacements usually suffice near the target."""
    n,b,d=arr.shape
    assert (n,d)==(100,2)
    sel=np.zeros(n,dtype=int)
    i=np.arange(n)
    for step in range(480):
        base=arr[i,sel]
        gap=goal-base.sum(0)
        if not gap.any():return sel,step
        dif=arr-base[:,None]
        dist=np.abs(dif-gap).sum(2)
        best=dist.min()
        if best<np.abs(gap).sum():
            a=np.flatnonzero(dist==best)
            a0,v=divmod(int(rng.choice(a)),b)
            sel[a0]=v
            continue
        previous={}
        for j,x in enumerate(dif):
            for k,(u,v) in enumerate(x):
                if (gap[0]-u,gap[1]-v) in previous:
                    a0,r=previous[gap[0]-u,gap[1]-v]
                    sel[j],sel[a0]=k,r
                    assert np.array_equal(arr[i,sel].sum(0),goal)
                    return sel,step+1
            for k,(u,v)in enumerate(x):previous[(u,v)]=(j,k)
        for j in rng.sample(range(n),5):sel[j]=rng.randrange(b)
    raise ArithmeticError("unreachable budget",goal.tolist(),gap.tolist())


def candidate(pair,ids):
    seq=[dialogue(row,ids)for row in pair]
    if max(len(x) for x,y,n in seq)>LIMIT:return
    return (sum(len(x)for x,y,n in seq),sum(n for x,y,n in seq))


def variable(ids,seed,b,key,wide,seen):
    pool=random.Random(100000000*seed+1000000*b+int(wide)*10000+m.SALT+301*m.LESSONS.index(key))
    counts=Counter()
    choices=[]
    lengths=[]
    used=set()
    for j in range(100):
        bag=[]
        sizes=[]
        for _ in range(5000):
            p,s,law,style=m.render(pool,key,wide,j)
            counts["drawn"]+=1
            if reserved(key,s):
                counts["reserved"]+=1
                continue
            a=candidate(p,ids)
            if a is None:
                counts["oversize"]+=1
                continue
            code=seal(sorted(p))
            if code in used or code in seen:
                counts["repeat"]+=1
                continue
            bag.append((p,s,law,style,code))
            used.add(code)
            sizes.append(a)
            if len(bag)==K:break
        assert len(bag)==K
        choices.append(bag)
        lengths.append(sizes)
    arr=np.array(lengths,dtype=np.int64)
    sel,steps=match(arr,np.array(GOALS[key]),pool)
    chosen=[choices[j][s] for j,s in enumerate(sel)]
    seen.update(v[-1]for v in chosen)
    stat=dict(block=b,key=key,wide=int(wide),before=arr[:,0].sum(0).tolist(),
              counts=dict(counts),changes=int((sel!=0).sum()),steps=steps,selected=list(GOALS[key]))
    return chosen,stat


def store(home,seed,arm,blocks,stats):
    ids=encoder(home)
    dest=home/f"v2worldschool{seed}"/arm
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/"course.json"
    x=np.zeros((BATCHES,ROWS,LIMIT),dtype="<i2")
    y=np.full_like(x,-100)
    book={k:[]for k in (*m.LESSONS,"old")}
    keys=list(book)
    receipts=[]
    for b,items in enumerate(blocks):
        rng=random.Random(m.SALT+917*seed+b)
        perm=rng.sample(range(100),100)
        total={k:[0,0]for k in book}
        for j,slot in enumerate(perm):
            arr=[]
            for key in keys:
                twins,scenario,law,style,code=items[key][slot]
                assert code==seal(sorted(twins))
                if key!="old":
                    assert not reserved(key,scenario)
                    assert all(len(z)==4 for z in twins)
                for x0 in twins:
                    row=dialogue(x0,ids)
                    arr.append(row)
                    total[key][0]+=len(row[0])
                    total[key][1]+=row[2]
                ins=[a for z in twins for a,_ in z]
                outs=[a for z in twins for _,a in z]
                fam=family(key,scenario)if key!="old" else scenario
                book[key].append((code,seal(fam),seal(law),seal(style),seal(ins),seal(outs)))
            rng.shuffle(arr)
            for u,(tokens,labels,n)in enumerate(arr):
                z=b*100+j
                t=len(tokens)
                assert t<=LIMIT and tokens[0]==0 and tokens.count(0)==1
                x[z,u,:t]=tokens
                y[z,u,:t]=labels
        assert all(total[key]==list(GOALS[key])for key in m.LESSONS)
        receipts.append(total)
    # Audit the mask independently of dialogue().
    mask=2*(x==2).cumsum(-1)-(x==3).cumsum(-1)
    assert abs(mask).max()==1 and not mask[:,:,-1].any()
    assert np.array_equal(y,np.where(mask==1,np.roll(x,-1,axis=-1),-100))
    files={"x.i16":x.tobytes(),"y.i16":y.tobytes(),"labels.json":json.dumps(book,separators=(",",":")).encode()}
    kinds=("pairs","families","laws","styles","prompts","replies")
    diversity={k:{n:len(set(a))for n,a in zip(kinds,zip(*data))}for k,data in book.items()}
    assert all(diversity[k]["pairs"]==(100 if arm=="repeat"else 1000)for k in m.LESSONS)
    info=dict(seed=seed,arm=arm,materials={k:digest(Path(__file__).with_name(k+".py"))
               for k in ("worldschool_balance","worldschool_material","foreshadow_cases","incharacter_cases","incharacter_lesson")},
             data={k:dh(v)for k,v in files.items()},blocks=receipts,old=seal(book["old"]),stats=stats,
             active=int((x!=0).sum())+ROWS*BATCHES,labels=int((y>=0).sum()),unique=diversity,
             first=dh(x[:100].tobytes()+y[:100].tobytes()),alphabet=ALPHABET)
    files[path.name]=json.dumps(info,sort_keys=True,separators=(",",":")).encode()
    for name,v in files.items():
        p=dest/name
        if not p.exists():
            with p.open("xb")as f:f.write(v)
        assert digest(p)==dh(v)
    print("course",seed,arm,info["active"],info["labels"],digest(path),flush=True)
    return info


def generate(home,seed):
    assert seed in (1,2,3)
    ids=encoder(home)
    common=[]
    for b in range(10):
        r=random.Random(m.SALT+701*seed+b)
        v=[]
        for j in range(100):
            pair=m.common(r,j)
            assert candidate(pair,ids)
            v.append((pair,(j%4,),j%4,0,seal(sorted(pair))))
        common.append(v)
    proofs=[]
    for wide in (False,True):
        blocks=[]
        seen=set()
        accounting=[]
        for b in range(10):
            block={"old":common[b]}
            for key in m.LESSONS:
                rows,s=variable(ids,seed,b,key,wide,seen)
                block[key]=rows
                accounting.append(s)
            blocks.append(block)
            print("paired",seed,int(wide),b,len(seen),flush=True)
        assert len(seen)==5000
        if not wide:
            repeated=[dict(blocks[0],old=c)for c in common]
            proofs.append(store(home,seed,"repeat",repeated,accounting[:5]))
        proofs.append(store(home,seed,"varied"if wide else "many",blocks,accounting))
    assert proofs[0]["first"]==proofs[1]["first"]!=proofs[2]["first"]
    assert all(len({seal(p[k])for p in proofs})==1 for k in ("blocks","old","active","labels"))
    return proofs


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    generate(Path(sys.argv[1]),int(sys.argv[2]))
