"""Frozen clause inventory and independent examiner for TWINHOLDR."""
from itertools import product
from random import Random
from collections import Counter
from twinhold_forms import sig,LABELS

SCENES=("The paper is clean.","I put the kettle on.","It was sunny yesterday.",
        "The flowers are out.","My desk is beside the window.","The fire is warm.",
        "I heard a bird outside.","The room has two doors.")
NOUNS=(("a reply","an illustration"),("a typed note","a sketch"),
       ("a written answer","a drawing"),("a short message","a picture"))
FORMS=(("Give me {} this time.","Do not give me {} this time."),
       ("Make {} for me now.","Do not make {} for me now."),
       ("Please prepare {} now.","Please do not prepare {} now."),
       ("Send me {} this time.","Do not send me {} this time."),
       ("Give me {} please.","Don't give me {} please."),
       ("Please send me {} today.","Please don't send me {} today."),
       ("Prepare {} now.","Don't prepare {} now."),
       ("Please make {} here.","Please do not make {} here."))
ASIDES=("The sun is out.","I heard a bell.","My tea is ready.","The street is empty.",
        "A truck went past.","My chair is blue.","That clock is slow.","My window is open.")
ORDERS={"revision":("Aa","aA","aB","Bb","Ab","bB"),
        "repetition":("ab","AA","aB","ba","Ab","BB")}
METHODS=("original","revision","repetition")
READERS=("ordered","gru","pair","block")


def tests():
    for d in range(2):
        for j,(scene,names,forms)in enumerate(product(SCENES,NOUNS,FORMS)):
            ua,ub=(forms[0].format(n)for n in names)
            va,vb=(forms[1].format(n)for n in names)
            mid=[ASIDES[(j//32+j//8+j)%8]]if d else []
            pairs=((va,vb),(ua,vb),(va,ub),(vb,va),(vb,ua),(ub,va),(ua,va),(va,ua),(ub,vb),(vb,ub))
            for (x,y),label in zip(pairs,LABELS,strict=True):
                yield ("aside"if d else "brief",j,label," ".join([scene,x,*mid,y]),"")


def edits(groups):
    assert len(groups)==256
    select=Random(741018).sample(list(groups),128)
    for j,key in enumerate(select):
        order=bool(j%2)
        scene,frame,first,second=key
        words={"A":frame[0].format(first),"B":frame[0].format(second),
               "a":frame[1].format(first),"b":frame[1].format(second)}
        address=groups[key]
        for rev in (0,1):
            for k in range(3):
                left=address[rev]+k
                y=(3-k)if order and k else k
                quotes={}
                for name,codes in ORDERS.items():
                    pair=codes[rev*3+y]
                    if order:pair=pair.translate(str.maketrans("AaBb","BbAa"))
                    quotes[name]=(" ".join([scene,words[pair[0]],words[pair[1]]]),k)
                yield left,quotes


def courses(c,old,changed):
    groups={}
    lookup={tuple(c.responses(x,n,f,r,True)):(x,f,*n,r)
            for x,n,f,r in product(c.BACKGROUND,c.NOUNS,c.FORMS,(0,1))}
    assert len(lookup)==512
    for k in sorted(changed[::3]):
        assert k%3==0
        *items,r=lookup[tuple(old[k:k+3])]
        groups.setdefault(tuple(items),{})[r]=k
    assert all(set(v)=={0,1}for v in groups.values())
    source={a:old.copy()for a in METHODS}
    moved=[]
    for j,rows in edits({k:groups[k]for k in sorted(groups)}):
        for key,v in rows.items():
            assert v[1]==old[j][1]
            source[key][j]=v
        moved.append(j)
    assert len(set(moved))==len(moved)==768
    scope=set(moved)
    for value in source.values():
        assert all(q==r for j,(q,r)in enumerate(zip(old,value))if j not in scope)
    def receipt(z):return Counter(tuple(w)for j in moved for w in c.clauses(z[j][0]))
    assert receipt(source["revision"])==receipt(source["repetition"])
    return source,moved
