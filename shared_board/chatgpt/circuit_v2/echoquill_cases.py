"""ECHOQUILL. Choose an exchange from emitted words only. Grade outcomes after free continuation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keystone_mask import index,ITEMS,pin,deck,PIN,ARMS,Lexicon,g,verify
MODES=("sham","body","last","echo","continuous","combined")
SLOTS=tuple(sorted((k,j)for k in ITEMS for j in range(3)))


def active(tape):
    words=[x for x in tape if x>=0]
    assert 1<=len(words)<=128 and tape==words+[-1]*(len(tape)-len(words))
    assert all(t>=8 for t in words[:-1])and (words[-1]>=8 or words[-1]==3)
    return words


def phrase(lex,tape):
    bits=active(tape)
    period=list(lex.ids("."))
    assert len(period)==1
    alphabet={tuple(lex.ids(w)):w for w in ITEMS}
    assert len(alphabet)==len(ITEMS)
    for u,piece in enumerate(bits):
        if u==0 or piece<8:continue
        for length in sorted({len(s)for s in alphabet}):
            stop=u+length
            k=alphabet.get(tuple(bits[u:stop]))
            if k is None or bits[stop:stop+1]!=period:continue
            earlier=lex.decode(bits[:u])
            if not earlier.endswith(" had the "):continue
            assert lex.decode(bits[:stop+1])==earlier+k+"."
            return k,u,stop,len(g.segments(earlier+k+"."))
    return "",-1,-1,0


def assignment(lex,tapes):
    # No desired object or other test label is needed to define an intervention.
    assert len(tapes)==12
    spots=[phrase(lex,t)for t in tapes]
    plan=[]
    for k,(item,start,period,sentence)in enumerate(spots):
        donor=k
        if item:
            for n in range(1,12):
                d=(k+n)%12
                name,x,y,j=spots[d]
                if name and item!=name and y-x==period-start:
                    donor=d
                    break
        other,b,c,_=spots[donor]
        word=tapes[donor][b:c]if k!=donor else []
        if word:
            assert item!=other and len(word)==period-start and word!=tapes[k][start:period]
            assert list(lex.ids(other))==word
        plan.append(dict(item=item,donor=donor,other=other if word else "",start=start,
                         period=period,sentence=sentence,word=word))
    return plan


def matrix(plan,tapes):
    # Equal-length replacement at the feedback ports. Prefix up through
    # period controlled only on eligible rows. No continuation can be read.
    old=[]
    new=[]
    change=[]
    keep=[]
    direction=[]
    for k,(p,tape)in enumerate(zip(plan,tapes,strict=True)):
        changed=bool(p["word"])
        first=p["start"]if changed else 128
        stop=p["period"]if changed else 128
        prefix=tape[:stop+1]if changed else []
        assert not prefix or len(prefix)==stop+1 and min(prefix)>=8
        raw=prefix+[-1]*(128-len(prefix))
        alt=raw[:]
        if changed:alt[first:stop]=p["word"]
        assert len(alt)==128 and (raw!=alt)==changed
        old.append(raw)
        new.append(alt)
        change.append([int(first<=j<stop)for j in range(128)])
        keep.append([int(first<=j)for j in range(128)])
        direction.append(p["donor"])
    return old,new,change,keep,direction


def marks(text,subject,donor,expected):
    parts=g.segments(text)
    options=index(0,SLOTS)
    problems={q:(obj,j)for obj,j,q,_,_ in options}
    assert len(problems)==36
    first=next((problems[q][0]for q in parts if q in problems),"")
    action=set()
    results=set()
    chain=set()
    for obj,j,q,v,e in options:
        pre=[s for s,line in enumerate(parts)if line==q]
        after=[s for s,line in enumerate(parts)if line==e]
        use=[s for s,line in enumerate(parts)if any(line[n:n+len(v)]==v for n in range(len(line)))]
        if use:action.add(obj)
        if after:results.add(obj)
        if any(u<w<y for u in pre for w in use for y in after):chain.add(obj)
    data=dict(matched=int(bool(first)),foreign=int(bool(first and first not in (subject,donor))))
    for name,tool in (("self",subject),("donor",donor),("wanted",expected)):
        for part,hit in (("need",first==tool),("used",tool in action),
                         ("effect",tool in results),("chain",tool in chain)):
            data[name+"_"+part]=int(bool(tool and hit))
    return data


def check(home,i):
    archive=verify(home,i)
    lex=Lexicon(home,i)
    for a in ARMS:
        news=[]
        for h in range(0,48,12):
            x=archive[a][str(h)]["both"]["branches"]["story"]["log"]["tape"]["ids"]
            z=assignment(lex,x)
            left,right,mask,tail,direction=matrix(z,x)
            for j,p in enumerate(z):
                if p["word"]:
                    assert max(k for k in range(128)if left[j][k]!=-1)==p["period"]
                    assert sum(mask[j])==len(p["word"])and tail[j][p["period"]]
                    assert left[j][p["start"]:p["period"]]!=p["word"]
                    assert direction[j]!=j
            news+=z
        print("ECHOQUILL",i,a,"announced",sum(bool(v["item"])for v in news),
              "exchangeable",sum(bool(v["word"])for v in news),
              "early",sum(bool(v["word"])and v["sentence"]<=2 for v in news),pin(news))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and pin(deck())==PIN
    for i in sys.argv[2:]:check(Path(sys.argv[1]),int(i))
