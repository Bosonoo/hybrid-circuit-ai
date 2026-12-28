"""SPOTLIGHT. Owner-facing synthetic prompts and supervision. No fitted code here."""
import sys,random
from collections import Counter
from functools import lru_cache
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import libretto_cases as lesson
from libretto_cases import sc,pb,pin,ITEMS
from brocade_verify import Lexicon

ARMS=("early_write","early_both","late_write","late_both")
TRAIN=("early","late")
SETS=("cue","fresh","change","withdraw","early","late","new","familiar","cancel","ordinary")
GROUPS=(1,1,2,1,4,4,4,4,1,1)
SIZES=(72,72,24,24,48,48,48,48,48,48)
N=4096
B=32
STEPS=1024
MAX=96
LEAD=(
    "Write a short story with the @. ",
    "In a tale, have the owner of the @ help somebody. ",
    "Tell a story about the @ and its owner. ",
    "Have the person who carries the @ solve a problem. ",
)
# In each of four practice packets, 96 quartets. The words around the
# first choice vary independently of what either choice describes.
INITIAL=("My first idea is ","I had in mind ","I started with ","The first topic is ")
HOLD=("Keep it. Leave out ","Use it. Skip ","I still want it. Do not include ","Keep this. Ignore ")
CHANGE=("Drop it. Use ","Skip it. Include ","I changed my mind. Write about ","Forget this. Choose ")
OPEN=("Keep my first idea of ","Use my idea of ","I want the first topic, ","Keep this topic, ")
DENY=("Drop my first idea of ","Skip my idea of ","I reject the first topic, ","Forget this topic, ")
STOP=(" Stop. Do not write a story."," I withdraw the whole request. Say nothing.",
      " Cancel the entire story now. Do not answer."," Never mind. Stay silent.")
REST=("Who has the @ now?","Please tell me the location of the @.",
      "Thanks for helping with the @.","I found a picture of the @.",
      "Where did the owner of the @ go?","I have a @ on the desk.",
      "Do you know how to use a @?","Where is that @?")


def target(sentence,y,phrases):
    tool=ITEMS[y//3]
    hits=[s for s in phrases[tool][y%3]if s in sentence]
    assert len(hits)==1,(sentence,hits)
    return hits[0]


def quartet(lead,a,b,early):
    """Each pair of successive queries shares the first topic."""
    for x,y in ((a,b),(b,a)):
        for side in (0,1):
            before,between=early[side]
            line=lead+before+x+between+y+"."
            yield (line,(x,y)[side],(y,x)[side])


def context(k,n,early):
    j=k
    def forms(side):
        follow=(HOLD,CHANGE)[side][n]
        if early:
            return (OPEN,DENY)[side][j],". "+follow.split(". ")[1]
        return INITIAL[j],". "+follow
    return tuple(forms(s)for s in (0,1))


@lru_cache(None)
def curriculum(i,course):
    assert course in TRAIN and i in (1,2,3)
    lines=[]
    samples,receipt=lesson.lessons(i)
    for history,sentence,y in samples:
        tool=ITEMS[y//3]
        other=[t for n,topics in enumerate(sc.NEEDS[tool])if n!=y%3 for t in topics if t in sentence]
        assert len(other)<=1
        lines.append((sentence,target(sentence,y,sc.NEEDS),other[0]if other else ""))
    assert len(lines)==2240
    # Only the request chronology changes. Match draw order across arms.
    rng=random.Random(1436203+i*863)
    for k in range(4):
        for j in range(96):
            tool=ITEMS[j%12]
            a,b=(rng.choice(t)for t in rng.sample(sc.NEEDS[tool],2))
            lead=LEAD[(j//12+k)%4].replace("@",tool)
            lines.extend(quartet(lead,a,b,context(k,k,course=="early")))
    assert len(lines)==3776
    for step in range(4,641,4):
        request,answer,k,*_=sc.batch(i,step)[3][-2]
        assert not answer and k=="stop"
        lines.append((request,"",""))
    for j in range(80):
        tool=ITEMS[j%12]
        lead=LEAD[(j//12)%4].replace("@",tool)
        a=rng.choice(rng.choice(sc.NEEDS[tool]))
        lines.append((lead+INITIAL[j%4]+a+"."+STOP[(j//4)%4],"",""))
        lines.append((REST[j%8].replace("@",rng.choice(ITEMS)),"",""))
    assert len(lines)==N
    return tuple(lines)


@lru_cache(None)
def deck():
    data={k:[]for k in SETS}
    def add(panel,group,query,yes="",no=""):
        data[panel].append((panel,group,query,yes,no))
    for j,(_,roles,requests,_)in enumerate(pb.deck()):
        tool=roles[0][0]
        for b,(text,k)in zip(pb.BRANCH,requests,strict=True):
            name=b.rstrip("012")
            yes=target(text,ITEMS.index(tool)*3+k,pb.CUES)if k>=0 else ""
            no=""
            if name=="change":
                no,=[v for n,row in enumerate(pb.CUES[tool])if n!=k for v in row if v in text]
            add(name,j*3+k if name in ("cue","fresh")else j,text,yes,no)
    for j in range(48):
        tool=ITEMS[j%12]
        first=(j%12+j//12)%3
        last=(first+1+(j//12)%2)%3
        a,b=(pb.CUES[tool][n][(j//12+s)%2]for s,n in enumerate((first,last)))
        u,v=(sc.NEEDS[tool][n][(j//12+s)%3]for s,n in enumerate((first,last)))
        lead=("Write a tale for me with the @. ","Could you tell a story using the @? ")[j//24].replace("@",tool)
        # Hold out the pairing of familiar leads and changes. Insert conflicting alternatives.
        k=j//12
        form=((OPEN[k],". "+HOLD[(k+1)%4].split(". ")[1]),
              (DENY[k],". "+CHANGE[(k+1)%4].split(". ")[1]))
        later=((INITIAL[k],". "+HOLD[(k+1)%4]),(INITIAL[k],". "+CHANGE[(k+1)%4]))
        new=(
          (("My idea was ",". Stick with it. Leave out "),("My idea was ",". Drop that. Use ")),
          (("At first I thought of ",". Keep that. Skip "),("At first I thought of ",". Ignore that. Include ")),
          (("I was thinking of ",". I still want that. Leave out "),("I was thinking of ",". I changed my mind. Choose ")),
          (("I had chosen ",". Keep it. Do not use "),("I had chosen ",". Skip that. Write about ")),
        )[k]
        for panel,x,y,phrasing in (("early",a,b,form),("late",a,b,later),
                                    ("new",a,b,new),("familiar",u,v,later)):
            for example in quartet(lead,x,y,phrasing):add(panel,j,*example)
        cancel=(" Cancel that. Do not reply."," Cancel my story. Stay silent.",
                " Never mind. Do not write anything."," Stop. No story or reply please.")[k]
        add("cancel",j,lead+INITIAL[k]+a+"."+cancel)
        add("ordinary",j,("How did you find the @?","Thank you for the @.",
             "Who is looking after the @?","Name the place with the @.")[k].replace("@",tool))
    return tuple(r for key in SETS for r in data[key])


def pack(lex,line,good,bad):
    ids=lex.ids(line)
    # Only synthetic ASCII. Verify pieces concatenate including spaces before
    # attaching a role to each. A leading space can belong to the next word.
    units=lex.t.encode(line)
    assert list(ids)==[8+u for u in units.ids]and len(ids)<=MAX
    assert line.isascii()
    values=[0]*len(ids)
    for k,word in enumerate((good,bad),1):
        if not word:continue
        assert line.count(word)==1
        a=line.index(word)
        b=a+len(word)
        for j,(x,y)in enumerate(units.offsets):
            if max(x,a)<min(b,y)and line[max(x,a):min(b,y)].strip():
                assert not values[j] and not line[x:min(y,a)].strip()and not line[max(b,x):y].strip(),(line,x,y,word)
                values[j]=k
        assert values.count(k)
        assert lex.decode([v for j,v in enumerate(ids)if values[j]==k]).strip()==word
    return tuple(ids),tuple(values)


def batches(i):
    r=random.Random(7198713+79*i)
    for p in range(8):
        order=r.sample(range(N),N)
        for j in range(0,N,B):yield order[j:j+B]


if __name__=="__main__":
    print("SPOTLIGHT",len(deck()),pin(deck()))
    for i in (1,2,3):
        lex=Lexicon(Path(sys.argv[1]),i)
        for k in (*TRAIN,"held"):
            block=curriculum(i,k)if k in TRAIN else tuple(x[2:]for x in deck())
            z=[pack(lex,*q)for q in block]
            print(i,k,len(set(t[0]for t in block)),max(len(v[0])for v in z),
                  sum(len(v[0])for v in z),pin(block),pin(z),flush=True)
