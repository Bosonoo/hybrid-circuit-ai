"""SPLICE. Examiner only, first lexical landmarks, no input to the writer."""
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookcloth_cases import deck,pin,PROBES
from bookcloth_counts import PIN
from brocade_verify import Lexicon

TRANSITIVE={
"lamp":"held shone lit aimed turned switched lifted brought placed",
"rope":"threw tied looped pulled lowered cast stretched wrapped",
"drum":"beat tapped struck played pounded hit rolled",
"camera":"took pointed clicked snapped lifted aimed photographed",
"blanket":"wrapped spread laid tucked covered put offered",
"map":"opened unfolded traced pointed followed marked spread",
"flute":"played blew lifted piped sounded",
"clock":"set checked watched looked pointed turned",
"card":"wrote drew sketched marked folded",
"kite":"flew lifted sent launched raised held",
"hat":"lent gave put held offered set",
"whistle":"blew sounded used held"
}
ACT={a:set(verbs.split())for a,verbs in TRANSITIVE.items()}
SITES=("start","need","verb","noun","last")
KINDS=("base","address","word","both","sham","donor")


def one(ids,t):
    # A word may straddle pieces, or begin with a separate space piece.
    # Include a single preceding space in the onset whenever it is present.
    for i,(left,right)in enumerate(ids):
        if left<=t<right:return i
    return -1


def find(lex,pieces,roles):
    actual=[v for v in pieces if v>=0]
    assert actual and 3 not in actual[:-1]
    text=lex.decode(actual)
    bounds=[]
    for j in range(len(actual)):
        n=len(lex.decode(actual[:j+1]))
        bounds.append((bounds[-1][1]if bounds else 0,n))
    (obj,name,_),(rival,other,_)=roles
    brands={obj,rival}
    subject={name,other}
    verb=noun=need=-1
    def at(t):
        return one(bounds,t-int(t>0 and text[t-1]==" "))
    dot=re.search("[.?!]",text)
    if dot:
        later=re.search("[a-zA-Z]",text[dot.end():])
        if later:need=at(dot.end()+later.start())
    for sentence in re.finditer("[^.?!]+",text):
        parts=list(re.finditer("[a-zA-Z]+",sentence.group()))
        if not any(word.group()in brands for word in parts):continue
        member=False
        for word in parts:
            t=word.start()+sentence.start()
            if noun<0 and word.group()in brands:noun=at(t)
            if word.group()in subject:member=True
            if member and verb<0 and word.group().lower()in set.union(*ACT.values()):verb=at(t)
    return dict(start=0,need=need,verb=verb,noun=noun,last=len(actual)-1)


def choices(lex,roles,pieces,sites):
    (a,_,_),(b,_,_)=roles
    def begins(x):return {lex.ids(" "+word)[0]for word in ACT[x]}
    x,y=begins(a),begins(b)
    group=sorted(x-y),sorted(y-x)
    assert min(map(len,group))>0
    zero,one=(lex.ids(t)for t in (a,b))
    n=0
    while n<min(len(zero),len(one))and zero[n]==one[n]:n+=1
    if n>=min(len(zero),len(one)):return group,None
    pos=sites["noun"]
    # The spelling port uses standalone names, never assume a fused token.
    if pos>=0:
        if lex.decode([pieces[pos]])==" ":pos+=1
        if pos+n<len(pieces)and tuple(pieces[pos:pos+n])==tuple(zero[:n]):
            if pieces[pos+n]in (zero[n],one[n]):return group,(pos+n,zero[n],one[n])
    return group,None


def test(home):
    data=deck()
    assert pin(data)==PIN and set(PROBES)==set(KINDS)
    for i in range(1,4):
        l=Lexicon(home,i)
        for _,_,roles,_ in data:
            obj,x,y=roles[0]
            raw=[*l.ids("It was fine. A boy wanted help. "),*l.ids(x),*l.ids(" held the "),
                 *l.ids(obj),*l.ids(" at "),*l.ids(y),*l.ids("."),3]
            marks=find(l,raw,roles)
            assert 0<marks["need"]<marks["verb"]<marks["noun"]<marks["last"]
            v,u=choices(l,roles,raw,marks)
            assert u and not set(v[0])&set(v[1])
            assert find(l,[3],roles)==dict(start=0,need=-1,verb=-1,noun=-1,last=0)
        print("landmarks",i,len(data))


if __name__=="__main__":test(Path(sys.argv[1]))
