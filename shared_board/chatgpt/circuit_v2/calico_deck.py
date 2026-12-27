"""CALICO. Construct, check and pin the common inputs and all three targets."""
from pathlib import Path
from collections import Counter
import json,shutil,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import calico_cases as c
import waybill_deck as previous
from waybill_deck import b,save

DECK="26a0a5cfc25139746825b71ff9d4fcc33bd46d881993cc7bc83349fa54e43d61"


def root(home,i):
    assert i in (1,2,3)and not any((x/".git").exists()for x in (home,*home.parents))
    return home/f"v2calico{i}"


def material():
    return {n:b.digest(Path(__file__).with_name(n+".py"))for n in
            ("calico_deck","calico_cases","waybill_deck","blueleaf_cases",
             "test_swatchbook_public","worldschool_material","worldschool_balance")}


def earlier(home,i,held):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    a,y,p=previous.old(home,i)
    rows=[]
    for j,batch in enumerate(a):
        blocked=False
        for s in batch:
            seq=[]
            for k in s:
                if k>=8:seq.append(int(k)-8)
                elif seq:
                    line=c.b.normalized(tok.decode(seq))
                    if line in held or set(line.split())&{n.lower()for n in c.b.NAMES}:blocked=True
                    seq=[]
            assert not seq
        if not blocked:rows.append(j)
        if len(rows)==c.N:break
    assert len(rows)==c.N
    return a[rows],y[rows],p,rows


def build(home,i):
    where=root(home,i)
    where.mkdir(exist_ok=True)
    assert shutil.disk_usage(home).free>17*2**30
    assert c.verify()==DECK
    held={c.b.normalized(q)for r in c.b.dataset()for q,_ in r["turns"]}
    held.update(c.b.normalized(q)for r in c.sw.deck()+c.issue()for q in r["lines"])
    ox,oy,prior,indices=earlier(home,i,held)
    x=np.zeros((c.N,12,256),dtype="<i2")
    y=np.full_like(x,-100)
    aux=np.zeros((c.N,10,4),dtype="<i2")
    x[:,10:],y[:,10:]=ox,oy
    counts=Counter()
    longest=active=reject=0
    seen=set()
    sizes=[]
    ids=b.encoder(home)
    for n,batch in enumerate(c.practice(i)):
        for j,(turns,ys,domain,order,h,rejected) in enumerate(batch):
            if h==0:reject+=rejected
            assert j%2==h and turns[-1][1]==ys[0]
            assert turns[:-1]==batch[j^1][0][:-1] and turns[-1][0]!=batch[j^1][0][-1][0]
            a,z,k=b.dialogue(turns,ids)
            assert len(a)<=256 and k>0
            words=[ids(s)for s in ys]
            diff=next(t for t,row in enumerate(zip(*words))if len(set(row))>1)
            tokens=[v[diff]for v in words]
            assert len(set(tokens))==3
            start=len(a)-2-len(words[0])
            assert a[start]==2 and tuple(z[start:-2])==words[0]
            at=start+diff
            assert z[at]==tokens[0] and a[at+1]==tokens[0]
            assert len(a[start+1:-1])==len(words[0])
            for alt in ys[1:]:
                other=b.dialogue(turns[:-1]+[(turns[-1][0],alt)],ids)[0]
                assert a[:at+1]==other[:at+1]and other[at+1]!=tokens[0]
            x[n,j,:len(a)]=a
            y[n,j,:len(z)]=z
            aux[n,j]=[at,*tokens]
            active+=len(a)
            counts[domain]+=1
            counts["late"]+=int(len(turns)==4)
            seen.add(b.seal(turns))
            longest=max(longest,len(a))
        sizes.append(int((y[n,:10]>=0).sum()))
    assert sum(counts[k]for k in ("write","order","named","mine"))==c.N*10
    assert np.all((x[:,:,0]==0)&(x[:,:,1]==1)) and np.all((y>=0).any(2))
    arrays={name+".i16":data.tobytes()for name,data in zip(("x","y","loss"),(x,y,aux))}
    for name,value in arrays.items():save(where/name,value)
    plan=dict(seed=i,code=material(),deck=DECK,swatch=c.b.digest(c.sw.deck()),old=prior,
              eligible=b.seal(indices),skip=indices[-1]+1-c.N,alphabet=b.ALPHABET,
              data={k:b.dh(v)for k,v in arrays.items()},counts=dict(counts),sizes=sizes,redraw=reject,
              labels=sum(sizes),rehearsal=int((oy>=0).sum()),unique=len(seen),longest=longest,active=active)
    save(where/"plan.json",json.dumps(plan,sort_keys=True,separators=(",",":")).encode())
    print("CALICO",i,counts,plan["skip"],active,longest,reject,len(seen),b.seal(plan),flush=True)


def load(home,i,arm):
    assert arm in c.MODES
    where=root(home,i)
    v=json.loads((where/"plan.json").read_bytes())
    assert v["seed"]==i and v["deck"]==DECK==c.verify()
    assert v["code"]==material()and v["alphabet"]==b.ALPHABET
    for k,h in v["data"].items():assert b.digest(where/k)==h
    x,y=[np.fromfile(where/(n+".i16"),dtype="<i2").reshape(c.N,12,256)for n in ("x","y")]
    contrasts=np.fromfile(where/"loss.i16",dtype="<i2").reshape(c.N,10,4)
    assert (y[:,:10]>=0).sum(axis=(1,2)).tolist()==v["sizes"]and min(v["sizes"])>0
    assert np.all(np.take_along_axis(y[:,:10],contrasts[:,:,:1],axis=2)==contrasts[:,:,1:2])
    return v,x,y,contrasts


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in map(int,sys.argv[2:]):build(Path(sys.argv[1]),i)
