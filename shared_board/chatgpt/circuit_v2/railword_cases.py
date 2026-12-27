"""Frozen measurements of the synthetic table. No checkpoint access here."""
from pathlib import Path
import random,sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tramline_cases as t

N=t.c.N
MODES=("ordinary","where","take","via","space","substitute")
DECK=t.seats()
REAL={(s,k):v for rows in DECK for s,k,v in rows}
HELD={(s,k)for s,k,v in DECK[2]}
R=random.Random(t.c.SALT)
CIRCLE=R.sample(range(N),N)
POS={v:i for i,v in enumerate(CIRCLE)}
SERVICE=R.sample(range(N),N)
assert all(CIRCLE[(POS[s]+SERVICE[k])%N]==v for (s,k),v in REAL.items())


def swap():
    r=random.Random(9527461)
    a=list(range(N))
    while True:
        r.shuffle(a)
        if all(k!=j for k,j in enumerate(a)):return a


def items(ids,decode,mode,index):
    assert mode in MODES
    form=MODES.index(mode) if mode in MODES[:4] else 0
    bare=t.pack(ids,index,form)
    if mode in MODES[:4]:return bare
    out=[]
    # First operand only. Never use the destination or any output for encoding.
    for raw,(s,k,_) in zip(bare,DECK[index],strict=True):
        old=t.LETTERS[s]
        station=t.LETTERS[s if mode=="space"else swap()[s]]
        a=ids(" "+old)
        b=ids(" ")+ids(station)
        assert len(a)==1 and len(b)==2 and raw.count(a[0])==1
        j=raw.index(a[0])
        z=raw[:j]+b+raw[j+1:]
        text=t.QUESTIONS[0].format(station,t.LETTERS[k].lower())
        assert decode([v-8 for v in z if v>=8])==text
        assert z[-2:]==(3,2) and len(z)==len(raw)+1
        out.append(z)
    assert len(set(out))==len(bare)
    return out


def examiner(output,letters,mode):
    # Convert raw token codes into indices for the examiner only.
    assert len(letters)==len(set(letters))==N and 3 not in letters
    code={v:j for j,v in enumerate(letters)}
    fixed={}
    independent=[]
    rows=[]
    for i,problems in enumerate(DECK):
        result=Counter()
        assert len(output[i])==len(problems)
        for (s,k,y),(u,ut,a,at,h,ht) in zip(problems,output[i],strict=True):
            end=int(h==3 and not ht)
            chosen=-1 if at else code.get(a,-1)
            stop=chosen if end else -1
            fixed[s,k]=stop
            alt=REAL[(swap()[s] if mode=="substitute"else s,k)]
            result.update(raw=int(not ut and code.get(u,-1)==y),chosen=int(chosen==y),
                          end=end,complete=int(stop==y),premature=int(a==3),ties=int(at or ht),
                          effective=int(stop==alt),valid=int(stop>=0),n=1)
            if stop>=0:
                d=(POS[stop]-POS[y])%N
                result["distance"]+=min(d,N-d)
                result["neighbour"]+=int(d==1 or d==N-1)
            if i==2:independent.append(int(stop==y))
        rows.append(dict(panel=i,distance=result["distance"],neighbour=result["neighbour"],
                         **{a:b for a,b in result.items()if a not in ("distance","neighbour")}))
    assert set(fixed)==set(REAL)
    res=diagnose(fixed)
    gate=int(sum(independent)>=103 and rows[2]["end"]==114
             and 10*res["held_strict"]>=9*res["held_n"])
    return rows,dict(**res,gate=gate),independent,fixed


def diagnose(fixed):
    stats=Counter()
    for k in range(N):
        ok=[(s,fixed[s,k])for s in range(N)if fixed[s,k]>=0]
        counts=Counter(y for s,y in ok)
        shifts=Counter((POS[y]-POS[s])%N for s,y in ok)
        stats["collisions"]+=sum(m*(m-1)//2 for m in counts.values())
        stats["missing"]+=N-len(counts)
        stats["permutation"]+=int(len(counts)==N)
        stats["rotation"]+=int(len(ok)==N and len(shifts)==1)
        stats["correct_rotation"]+=int(shifts[SERVICE[k]]==N)
        stats["modal"]+=max(shifts.values(),default=0)
        if SERVICE[k]==0:stats["identity"]=sum(s==y for s,y in ok)
    for (s,k),v in REAL.items():
        first=fixed[s,k]
        for b in range(N):
            answer=REAL[v,b]
            second=fixed.get((first,b),-1)
            last=int(second==answer)
            both=int(first==v and last)
            held=(s,k)in HELD and (v,b)in HELD
            for label,sel in (("all",True),("held",held),("distinct",held and (s,k)!=(v,b))):
                if sel:
                    stats[label+"_n"]+=1
                    stats[label+"_last"]+=last
                    stats[label+"_strict"]+=both
    assert 0<stats["distinct_n"]<=stats["held_n"]<stats["all_n"]==N**3
    return dict(stats)
