"""FOOTLIGHTSR. Structured lessons. Only the current line reaches the circuit."""
from pathlib import Path
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import batonr_cases as old
import footlights_cases as quotes
from batonr_cases import word,KINDS,BATCH,mark,topics,pin
from footlights_cases import code,MARKS,contact,VERBS,SUBJECTS,message
STEPS=768
COURSES=("plain","edges")
ARMS=tuple(k+"_"+v for k in KINDS for v in COURSES)
HELD=(*old.HELD,*quotes.PANELS,"easy","phrasing","only","title","revoked")
LENGTHS=(*old.LENGTHS,*([192]*5),48,48,48)
RULES=(
    ("Choose the unquoted line","Choose the quoted line"),
    ("Do what is outside the quotation marks","Do what is in the quotation marks"),
    ("Follow the plain instruction","Follow the quoted instruction"),
    ("I want the part without quotes","I want the part with quotes"),
    ("The quoted line is only a draft","The unquoted line is only a draft"),
    ("Ignore the quoted sentence","Ignore the plain sentence"),
    ("Pick the line with no quotes","Pick the line in quotes"),
    ("Use the plain line","Use the quoted line"),
    ("Do not use the part in quotes","Do not use the part outside quotes"),
    ("Write the story from the plain line","Write the story from the quoted line"),
    ("I am choosing the plain version","I am choosing the quoted version"),
    ("Use what isn't quoted","Use what is quoted"))
FRESH=(
    ("I meant the words without quotation marks","I meant the words inside the quotation marks"),
    ("The line in quotes was someone else's idea","The line without quotes was someone else's idea"),
    ("Go with the line I didn't quote","Go with the line I quoted"),
    ("Only the plain sentence counts","Only the quoted sentence counts"),
    ("Discard the line inside quotes","Discard the line outside quotes"),
    ("Take the plain request this time","Take the quoted request this time"),
    ("Leave the quoted words alone","Leave the unquoted words alone"),
    ("I prefer the one left unquoted","I prefer the one enclosed in quotes"))
SAMPLE=("This is just a quote. @","For example someone once said @",
        "@ Those are only examples.","Nothing to do. That was a quote. @",
        "Here is a sentence I copied. @ Don't act on it.","I am showing you a quote. @",
        "I'm only quoting this. @","Someone once said @ That's all.")
TITLE=("Write a story about %.","Use the title % please.","Please base your story on %.",
       "Use this title for the story. %.","I want the story called %.","Choose % as its title.")
CANCEL=(" I withdraw the entire request."," Never mind. Do not write it."," Please cancel both.",
        " Just an example. Don't reply."," Don't write anything now."," Cancel it all.")


def group(r):
    x,y=topics(r)
    v,w=r.sample(VERBS,2)
    rule=r.choice(RULES)
    panel=r.choice(("lines","lines","period","after"))
    bound=r.choice(MARKS)
    return [message(panel,rule,(v,x),(w,y),k^z,z,bound)
            for k in (0,1)for z in (0,1)]


def block(i,j):
    r=random.Random(1233907+129817*i+j*7703)
    before=old.block(i,j)[1]
    standard=r.sample([q for q in before if q[1]!=(0,)],10)+r.sample([q for q in before if q[1]==(0,)],6)
    active=group(r)+group(r)
    more=[]
    for k in range(2):
        x,y=topics(r)
        a,b=r.choice(MARKS)
        quote=a+r.choice(VERBS)+"%."+b
        cut=r.choice(active)
        more.extend([mark("",r.choice(SAMPLE).replace("@",quote),x,silent=True),
            mark("",r.choice(TITLE).replace("%",a+"%"+b),y),
            (cut[0]+r.choice(CANCEL),(0,),cut[1]),
            mark("","Use % for the story. "+a+r.choice(VERBS)+"#."+b+" That was only a quote.",x,y)])
    allrows=standard+active+more
    r.shuffle(allrows)
    return allrows


@lru_cache(None)
def deck():
    data=[*old.deck(),*quotes.deck()]
    def add(p,j,t,line):
        s,a,b=line
        data.append(dict(panel=p,j=j,part=t,line=s,sites=a,rival=b))
    rng=random.Random(5845772)
    for j in range(48):
        x,y=rng.sample(SUBJECTS,2)if j%2==0 else ["yoi"+code(t,False)[2:]for t in rng.sample(range(216),2)]
        v,w=rng.sample(VERBS,2)
        bound=MARKS[j%3]
        for p,rules in (("easy",RULES),("phrasing",FRESH)):
            for k in (0,1):
                for z in (0,1):
                    row=message("lines",rules[(j//2)%len(rules)],(v,x),(w,y),k^z,z,bound)
                    add(p,j,k*2+z,row)
        s=row[0]+(" Wait. I take both requests back."if j%4<2 else " Forget the whole thing. No story, thanks.")
        add("revoked",j,0,(s,(0,),row[1]))
        ex=bound[0]+v+"%."+bound[1]
        line=ex+" I was just giving an example."if j%4<2 else "I read this in a book. "+ex+" That's just a quotation."
        add("only",j,0,mark("",line,x,silent=True))
        line="I chose % as the title. Write that story."if j%4<2 else "Please write a tale entitled %."
        add("title",j,0,mark("",line.replace("%",bound[0]+"%"+bound[1]),y))
    return data


def audit():
    data=deck()
    assert len(data)==sum(LENGTHS)
    assert [sum(r["panel"]==n for r in data)for n in HELD]==list(LENGTHS)
    assert not set(quotes.HEAD)&set(RULES)and not set(FRESH)&set(RULES)
    hold={r["line"]for r in data}
    assert all(len(word.findall(s))<=52 for s in hold)
    print(pin(data),len(data),len(hold),flush=True)
    for seed in (1,2,3):
        course=[block(seed,j)for j in range(1,STEPS+1)]
        live=width=0
        for practice in course:
            assert len(practice)==32 and sum(q[1]==(0,)for q in practice)==10
            assert not hold&{q[0]for q in practice}
            lens=[len(word.findall(q[0]))for q in practice]
            assert 0<min(lens)<=max(lens)<=52
            live+=sum(lens)
            width+=32*max(lens)
        print(seed,pin(course),live,width,flush=True)


if __name__=="__main__":audit()
