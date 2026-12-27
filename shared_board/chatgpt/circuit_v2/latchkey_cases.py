"""LATCHKEY. Audit the current word and the word from the last turn separately."""
from pathlib import Path
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import threader2_cases as t
from threader_cases import c,pin,pattern,tagged,ARMS

PANELS=("common","new","invented")
MODES=("still","sham","field","flat","wrong")
KINDS=("named","both","prior","quiet")
OTHER=("bucket","ring","pen","purse","key","brush","shoehorn","ticket","medal","coin","tent","guitar")
IMAGINED=("fimra","busef","ramenol","dibva","zumpo","zodi","fenbot","dyla","pokan","visalt","wuget","ralden")
ACCOUNT=3816707
ASK=(
    ("First of all, who has ~?","First of all, where is ~?"),
    ("Would you say who has ~ now?","Would you say where ~ is now?"),
    ("Please give the name of the person carrying ~.","Please give the place for ~."),
    ("I forgot. Who has ~?","I forgot. Where is ~?"),
    ("Tell me again, who is carrying ~?","Tell me again, where did ~ go?"),
    ("Quickly please. Who has ~?","Quickly please. Where is ~ now?"))
PREVIOUS=("it","that one","the same one","this item","that","the selected one")
RIVAL=(("Leave the % out of this. ~","~ Forget the %."),
       ("Ignore the % for now. ~","~ Never mind the %."),
       ("I am done with the %. ~","~ Leave out the %."))
HUSH=(" No, hold on. Do not answer."," Wait. Say nothing this time."," Cancel it. No answer please.")


def deck():
    out=[]
    for label,raw in enumerate((c.ITEMS,OTHER,IMAGINED)):
        ring=random.Random(ACCOUNT+label*11).sample(list(raw),12)
        for k in range(12):
            people=random.Random(ACCOUNT+137*k).sample(c.PEOPLE,2)
            places=random.Random(ACCOUNT+331*k).sample(c.SITES,2)
            items=(ring[k],ring[(k+1)%12])
            # Match syntax across all three sets of words.
            r=random.Random(ACCOUNT+547*k)
            for b,(owner,roles,_)in enumerate(c.block(r,people,items,places,False,False,False)):
                j=4*k+b
                series=[]
                for t0 in range(2):
                    word,alternative=items[t0],items[1-t0]
                    variant=(k+2*b+3*t0)%6
                    form=ASK[variant]
                    def question(kind,action):
                        other=kind=="prior"
                        line=form[action].replace("~",PREVIOUS[variant]if other else "the "+word)
                        if kind=="both":
                            n=(b+action+t0)%2
                            line=RIVAL[variant%3][n].replace("~",line).replace("%",alternative)
                        if kind=="quiet":line+=HUSH[(k+action+t0)%3]
                        return tagged(line,1 if kind=="quiet"else 3+action,None if other or kind=="quiet"else word)
                    series.append({kind:tuple(question(kind,a)for a in range(2))for kind in KINDS})
                out.append((label,j,owner[0][0],roles,series))
    return out


def contacts():
    return [(g,j,z,k,t0,a,r[0],r[1],r[2])for z,(g,j,_,_,p)in enumerate(deck())
            for k in KINDS for t0 in range(2)for a,r in enumerate(p[t0][k])]


def other(j):
    return (j//48)*48+((j%48+24)%48)


def audit():
    d=deck()
    assert len(d)==len(set(r[2]for r in d))==144
    assert len(set(c.ITEMS+OTHER+IMAGINED+t.UNSEEN))==48
    for j,(g,v,a,w,l)in enumerate(d):
        k=other(j)
        assert other(k)==j and not set(row[0]for row in w)&set(row[0]for row in d[k][3])
        assert j==48*g+v
        assert set(w[0]).isdisjoint(set(w[1]))
        for i in range(2):
            for kind in KINDS:
                for line,y,site in l[i][kind]:
                    words=pattern.findall(line)
                    assert 0<len(words)<=52 and len(line)<=256
                    if kind in ("named","both"):assert words[site-1]==w[i][0]
    s=contacts()
    assert len(s)==2304
    print("LATCHKEY",pin(d),pin(s),len(set(q[6]for q in s)),"distinct questions")
    return d


if __name__=="__main__":
    audit()
    exp={q[6]for q in contacts()}
    for i in (1,2,3):
        course={q[0]for batch in t.samples(i)for q in batch}
        print(i,len(exp&course),"exact selector practice contacts",sorted(exp&course)[:2])
