"""TINKER. Hold out the joint assignment and rebuild the verified rehearsal lanes."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import tinker_cases as c
import briar_deck as prior
from briar_deck import b,prev,Tokenizer,normal,record,reserved

EXAM="8c8672f163c2bdb485989fd1e5eecc95c8d5dac3aa4cf0e4b627c05c9419113a"


def code():
    return dict(prior.code(),**{k:b.digest(Path(__file__).with_name(k+".py")) for k in
           ("tinker_world","tinker_cases","tinker_deck")})


def audit(home,ids):
    held=prior.audit(home,ids)
    assert c.audit()==EXAM
    for k in c.PANELS:
        for z in (0,1):
            for item in c.panel(k,z):
                for val in [*item["story"],*item["discuss"],item["extra"]]:
                    ids(val)
                    held.add(normal(val))
    return held


def build(home,i,arm):
    assert i in (1,2,3)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids=b.encoder(home)
    held=audit(home,ids)
    ox,oy,previous=prev.old(home,i)
    # Old practice only. Screen complete user prompts and prevent any
    # novel plot, rare guest or held question from entering through rehearsal.
    dropped=[]
    take=[]
    rare={n.lower() for q in c.s.GUESTS for n in q}
    for j in range(len(ox)):
        nope=False
        for v in ox[j]:
            parts=[]
            for u in v:
                if u>=8:
                    parts.append(int(u)-8)
                elif parts:
                    val=normal(tok.decode(parts))
                    if val in held or rare & set(val.split()):
                        nope=True
                    parts.clear()
            assert not parts
        (dropped if nope else take).append(j)
    assert len(take)>=500
    n=c.STEPS
    x=np.zeros((n,4,c.WIDTH),dtype="<i2")
    y=np.full_like(x,-100)
    e=np.zeros_like(x)
    stats=[]
    shorts=0
    short_size=[]
    for j in range(n):
        # Lane 3 reuses earlier practice, cycling complete pairs.
        for v in range(2):
            row=take[(2*j+v)%len(take)]
            here=slice(v*512,(v+1)*512)
            x[j,3,here]=ox[row].reshape(-1)
            y[j,3,here]=oy[row].reshape(-1)
        for k,(turns,t,event,child,frame) in enumerate(c.pair(i,j,arm)):
            a,z,focus,first,begin,finish=record(turns,t,event,ids,tok,held)
            assert len(a) <= c.WIDTH, (i,j,k,len(a))
            x[j,k,:len(a)]=a
            y[j,k,:len(a)]=z
            e[j,k,:len(a)]=focus
            stats.append((j,k,len(a),first,begin,finish,frame,t,finish-begin))
        offset=0
        for task in c.briefs(i,j,arm):
            reserved(task,held)
            a,z,_=b.dialogue(task,ids)
            assert offset+len(a)<=c.WIDTH
            x[j,2,offset:offset+len(a)]=a
            y[j,2,offset:offset+len(a)]=z
            offset+=len(a)
            shorts+=1
        short_size.append(offset)
    assert np.all((x[:,:,0]==0)&(x[:,:,1]==1))
    assert x.min()==0 and x.max()<4096 and y.max()<4096
    assert np.all((y>=0).sum(-1)>0) and not ((y<0)&(e>0)).any()
    assert np.all((y<0) | (y==np.roll(x,-1,axis=-1)))
    assert shorts==5*n and e[:,2:].sum()==0
    mat=np.asarray(stats,dtype="<i4")
    msg=dict(seed=i, steps=n, width=c.WIDTH, alphabet=b.ALPHABET, exam=EXAM,
             practice=c.exercise(i,arm),arm=arm, x=b.dh(x.tobytes()), y=b.dh(y.tobytes()),
             e=b.dh(e.tobytes()), stats=b.dh(mat.tobytes()), source=code(), old=previous,
             dropped=len(dropped), rehearsal=b.seal(take), short=shorts,longest_short=max(short_size),
             sizes=(y>=0).sum((0,2)).tolist(), marks=int(e.sum()), latest=int(mat[:,3].max()),
             max_length=int(mat[:,2].max()), min_length=int(mat[:,2].min()),
             across=int((mat[:,3]>=256).sum()), twice=int((mat[:,3]>=512).sum()),
             unled=int((mat[:,7]==0).sum()), longest_story=int(mat[:,8].max()))
    return json.loads(json.dumps(msg)), x,y,e



def pins(home,i):
    runs={}
    for arm in c.ARMS:
        brief,x,y,e=build(home,i,arm)
        assert brief["across"]==2048 and brief["twice"]==0
        assert e[:,:2,256:512].any(-1).all()
        assert np.all(y[:,:,0]==-100) and np.all(x[:,:,0]==0)
        print(i,arm,b.seal(brief),brief["sizes"],brief["max_length"],brief["latest"],flush=True)
        runs[arm]=x,y,e
    fixed,varied=[runs[q]for q in c.ARMS]
    for k in range(3):
        assert np.array_equal(fixed[k][:,3,:],varied[k][:,3,:])
    assert not np.array_equal(fixed[0],varied[0])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for n in map(int,sys.argv[2:]):pins(Path(sys.argv[1]),n)
