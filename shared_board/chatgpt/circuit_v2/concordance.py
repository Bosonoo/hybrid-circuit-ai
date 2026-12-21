"""CONCORDANCE. Exact word alignment, without publishing or truncating any story."""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from midstream_cases import clean,exact,first
from scriptorium_cases import named,cases,N


def suffix(words):
    """Rank words, then pairs, fours and so on. Keep every level for exact LCP."""
    rank=np.asarray(words,dtype=np.int32)
    n=len(rank)
    assert n and int(rank.min())>0
    rows=[rank]
    k=1
    while k<=n:
        shifted=np.zeros_like(rank)
        shifted[:n-k]=rank[k:]
        sa=np.lexsort((shifted,rank)).astype(np.int32)
        a,b=rank[sa],shifted[sa]
        changed=(a[1:]!=a[:-1])|(b[1:]!=b[:-1])
        if changed.all():
            return rows,sa
        next_=np.empty_like(rank)
        next_[sa[0]]=1
        next_[sa[1:]]=1+np.cumsum(changed,dtype=np.int32)
        rows.append(next_)
        rank=next_
        k*=2
    raise AssertionError("suffixes must eventually differ")


def match(ranks,sa,source,queries):
    """Maximum common prefix with a different start in source.

    In lexicographic order any maximum at the left or right is attained at
    that side's nearest eligible neighbour. Each turn has its own delimiter.
    There is no hash equality, offset tolerance or cross-turn continuation.
    """
    out=np.zeros(len(queries),np.int32)
    if not len(queries) or not source.any():
        return out
    inv=np.empty_like(sa)
    inv[sa]=np.arange(len(sa),dtype=inv.dtype)
    at=inv[queries]
    valid=np.flatnonzero(source[sa])
    for side,move in (("left",-1),("right",0)):
        numbers=np.searchsorted(valid,at,side=side)+move
        ok=(numbers>=0)&(numbers<len(valid))
        ids=np.flatnonzero(ok)
        target=queries[ids]
        other=sa[valid[numbers[ids]]]
        assert np.all(target!=other)
        length=np.zeros_like(target)
        for i in reversed(range(len(ranks))):
            r=ranks[i]
            a,b=target+length,other+length
            assert np.all(a<len(r)) and np.all(b<len(r))
            length+=(r[a]==r[b]).astype(np.int32)*(1<<i)
        out[ids]=np.maximum(out[ids],length)
    return out


class Collection:
    def __init__(self):
        self.vocab={}
        self.chunks=[]
        self.which=[]
        self.count=0
        self.gaps=0

    def add(self,words,group):
        # Even IDs for lexical types, a new odd ID at every boundary.
        start=self.count
        self.gaps+=1
        raw=np.empty(len(words)+1,np.int32)
        raw[:-1]=[self.vocab.setdefault(s,2*(len(self.vocab)+1)) for s in words]
        raw[-1]=2*self.gaps-1
        self.chunks.append(raw)
        category=np.full(len(raw),group,dtype=np.int8)
        category[-1]=-1
        self.which.append(category)
        self.count+=len(raw)
        return start,len(words)

    def run(self,groups,requested):
        ranks,sa=suffix(np.concatenate(self.chunks))
        part=np.concatenate(self.which)
        ids=np.flatnonzero(np.isin(part,requested)).astype(np.int32)
        return ids,[match(ranks,sa,part==g,ids) for g in groups]


def counts(length):
    length=np.asarray(length,np.int32)
    words=len(length)
    longest=int(length.max(initial=0))
    assert np.all(length>=0) and np.all(length+np.arange(words)<=words)
    ranges=np.where(length>=16,length,0)
    pos=np.arange(words)
    covered=int((np.maximum.accumulate(pos+ranges)>pos).sum())
    return dict(longest=longest,four=int((length>=4).sum()),eight=int((length>=8).sum()),
         sixteen=int((length>=16).sum()),covered=covered,
         extensive=int(longest>=64 or (words>0 and covered*2>=words)))


def twins(a,b):
    c=Collection()
    c.add(a,1)
    c.add(b,2)
    _,(x,y)=c.run([1,2],[1,2])
    n=len(a)
    return [(counts(x[:n])["longest"],counts(y[:n])),
            (counts(y[n:])["longest"],counts(x[n:]))]


def documents(a,b,turns):
    """Yield lengths including self-repetition, both lessons and corresponding twin."""
    c=Collection()
    opens=[set(),set()]
    for k,rows in enumerate((a,b)):
        for msg in rows:
            v=tuple(clean(first(msg)))
            if v:
                opens[k].add(v)
            c.add(clean(msg),k)
    since=c.count
    book=[]
    for group in turns:
        assert len(group)==2
        words=[clean(text) for _,text in group]
        other=twins(*words)
        for j,(title,_) in enumerate(group):
            w=words[j]
            c.add(w,2)
            own,twin=other[j]
            start=tuple(clean(first(title)))
            book.append(dict(n=len(w),has_first=int(bool(start)),paired_open=int(start in opens[0]),
                retained_open=int(start in opens[1]),repeats=own,
                **{"twin_"+k:v for k,v in twin.items()}))
    if not book:
        return
    ids,(x,y)=c.run((0,1),[2])
    assert len(x)==len(y)==sum(r["n"] for r in book)
    offset=0
    for row in book:
        n=row["n"]
        if n:
            assert ids[offset]==since and ids[offset+n-1]==since+n-1
        u=x[offset:offset+n]
        v=y[offset:offset+n]
        for key,data in (("paired_",u),("retained_",v),("",np.maximum(u,v))):
            row.update({key+k:b for k,b in counts(data).items()})
        yield row
        offset+=n
        since+=n+1


def transfer(sets):
    """Question and late mention must both transfer, in both directions."""
    assert sets["sham"]==sets["return"]
    out=[]
    for j,t in enumerate(cases("return")):
        names=[named("return",t,d[j]) for d in sets["return"]]
        available=int(bool(all(names) and names[0].casefold()!=names[1].casefold()))
        def fact(stage,d,source):
            b=sets[stage][d][j]
            assert b["opening"]==sets["return"][d][j]["opening"]
            end=clean(b["story"]["text"])[900:]
            return int(available and names[source].casefold() in end and
                   names[1-source].casefold() not in end and exact(b["name"],names[source]))
        score=dict(j=j,distinct=available)
        for name,stage,swap in (("own","return",0),("sham","sham",0),("swapped","swap",1),
                                  ("resist","swap",0),("erased","erase",0)):
            values=[fact(stage,d,d^swap) for d in (0,1)]
            score[name]=sum(values)
            score[name+"_pair"]=values[0]*values[1]
        score["bilateral"]=score["own_pair"]*score["swapped_pair"]
        score["lost"]=score["own_pair"]*(1-score["erased_pair"])
        out.append(score)
    assert len(out)==N
    return out
