"""TWINLAMP. Two proposals, then a decision. Only owner pieces enter the circuit."""
from pathlib import Path
from functools import lru_cache
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import spotlightr_cases as later
from spotlight_cases import pin,LEAD,ITEMS,sc,pack,Lexicon,B,MAX

ARMS=("joint","fade","route","split")
SETS=(*later.SETS,"syntax","delay","cancelled")
SIZES=(*later.SIZES,48,48,48)
GROUPS=(*later.GROUPS,4,4,2)
N=5760
STEPS=8*N//B
POST=("after","syntax","delay")
OFF=("withdraw","cancel","ordinary","cancelled")
LEADS=(
    ("One idea is ",". Another idea is "),
    ("I thought of ",". I also thought of "),
    ("My first plan is ",". My second plan is "),
    ("The first option is ",". The second option is "),
)
CHOOSE=(
    (" Keep the first idea. Drop the second idea."," Drop the first idea. Keep the second idea."),
    (" Use the first one. Ignore the second one."," Ignore the first one. Use the second one."),
    (" Skip the second topic. Include the first topic."," Skip the first topic. Include the second topic."),
    (" Use the first option. Leave out the second option."," Use the second option. Leave out the first option."),
    (" Keep the first. Skip the second."," Keep the second. Skip the first."),
    (" Write about the first plan. Reject the second plan."," Reject the first plan. Write about the second plan."),
    (" Drop the second. Use the first."," Drop the first. Use the second."),
    (" I pick the first idea. Forget the second idea."," I pick the second idea. Forget the first idea."),
)
CANCEL=(
    " Forget both. Do not answer."," Cancel the story. Stay silent.",
    " Use neither. Do not reply."," Never mind. Say nothing.",
)
HELD=(
    (" Use the first topic. Skip the second topic."," Use the second topic. Skip the first topic."),
    (" Keep the first one. Leave out the second one."," Leave out the first one. Keep the second one."),
    (" Drop the second plan. Include the first plan."," Drop the first plan. Include the second plan."),
    (" Ignore the second idea. Pick the first idea."," Pick the second idea. Ignore the first idea."),
)
PAUSE=" I needed a little time to make up my mind."
REFUSE=(" No story now. Do not answer."," Forget both ideas. Say nothing.",
        " I cancel both ideas. Do not reply."," Drop both. Stay silent.")


def pair(lead,a,b,link,post,quiet="",delay=""):
    for x,y in ((a,b),(b,a)):
        common=lead+link[0]+x+link[1]+y+"."+delay
        if quiet:
            yield common+quiet,"",""
        else:
            for s in (0,1):
                yield common+post[s],(x,y)[s],(y,x)[s]


@lru_cache(None)
def curriculum(i):
    data=list(later.curriculum(i,"cross"))
    rng=random.Random(7349027+197*i)
    for j in range(384):
        obj=ITEMS[j%12]
        x,y=(rng.choice(t)for t in rng.sample(sc.NEEDS[obj],2))
        lead=LEAD[(j%12+j//12)%4].replace("@",obj)
        link=LEADS[(j//96+j%12)%4]
        choice=CHOOSE[(j//12)%8]
        data.extend(pair(lead,x,y,link,choice))
        if j//12 in (0,5,10,15,20)or j//12==25 and j%3==0:
            data.extend(pair(lead,x,y,link,choice,CANCEL[(j//12+j%12)%4]))
    assert len(data)==N
    return tuple(data)


@lru_cache(None)
def deck():
    base=later.deck()
    tail=[t for t in base if t[0]=="after"]
    more=[]
    for kind in ("syntax","delay","cancelled"):
        for j in range(48):
            _,idx,_,a,b=tail[4*j]
            assert idx==j
            k=j//12
            lead=("Have the owner of the @ help in a short story. "if k%2 else
                  "Tell me a tale about the person with the @. ").replace("@",ITEMS[j%12])
            link=("My first idea is ",". My second idea is ")
            for row in pair(lead,a,b,link,HELD[k],
                    REFUSE[k]if kind=="cancelled"else"",PAUSE if kind=="delay"else""):
                more.append((kind,j,*row))
    return (*base,*more)


def batches(i):
    r=random.Random(7198713+79*i)
    for _ in range(8):
        order=r.sample(range(N),N)
        for j in range(0,N,B):yield order[j:j+B]


if __name__=="__main__":
    print("TWINLAMP",len(deck()),pin(deck()))
    for i in (1,2,3):
        lex=Lexicon(Path(sys.argv[1]),i)
        for name,block in (("lesson",curriculum(i)),("exam",tuple(x[2:]for x in deck()))):
            z=[pack(lex,*q)for q in block]
            print(i,name,len(set(t[0]for t in block)),max(len(v[0])for v in z),
                  sum(len(v[0])for v in z),pin(block),pin(z),flush=True)
