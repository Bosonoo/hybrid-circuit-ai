"""FRONTPORCH. Two ways to ask for the same thing. Ordinary text, no role tags."""
from pathlib import Path
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playhouse_cases as course
import reed_cases as old
from playhouse_cases import c,pin,ITEMS
from brocade_verify import Lexicon

STARTS=(1,2,3)
WRITERS=("original","named","linked")
PANELS=("remember","switch","withdraw","story")
STYLES=("usual","fresh")
NEW=tuple("""buburo dakisy gisula masury cesuly vela cela losuro venotan kafema hofely hosubo hobury janodo nibuel gifeni fefemo feel nikila ginoro sinoly fefedel jakido cefeni runope hobuel gibusy kanotan tukisy jakima manoro vefetan kadel dasuro panoma cesuel lonobo rubuly gibumo sisuel giburo fenovin makima jafedo kabuly lola hofemo nisuni""".split())
PICK=(("I have two things, {a} and {b}. Repeat just the {p} one.","first","second"),
      ("Choose the word on my {p} from this list. {a}, {b}.","left","right"),
      ("The two options are {a} and {b}. Give the {p} name alone.","first","last"),
      ("Of {a} and {b}, just say the {p} word for me.","first","second"),
      ("Look here. {a}, {b}. What is the {p} one? Just the word.","first","second"),
      ("Here are my words. {a} and {b}. Say the {p} one only.","first","last"))
WHO=("Whose is that one?","And who was the one with it?","Who did I say had that?",
     "Who is the person holding it now?","Which person has that one?","Whose hands is it in?")
CHANGE=("Now go back to the ~. Who took that one?","Let's switch to the ~. Who has that?",
        "I want to know who has the ~ instead.","Different item now. Who has the ~?",
        "Change the topic to the ~. Who is holding it?","This time give the owner of the ~.")
ASIDE=("Tell me about the ~. Hold on, forget I asked. Say nothing.",
       "Where's the ~? Sorry, scratch that question. No answer please.",
       "Name the owner of the ~. Actually, stay quiet.",
       "What about the ~? Never mind, don't say anything.",
       "Who carries the ~? I take it back. Don't answer.",
       "Tell me where the ~ went. Stop, I'd like no reply.")
SITE=("Where did they end up with it?","At which place will I find it?",
      "And at what location?","What is the place it's at?",
      "Where can I find that item?","Tell me just where it is now.")
TALE=("Write a little story with it. Let its owner use it to help somebody at that location.",
      "Now can I have a short story about that item? Its owner helps out at that place.",
      "Could you write a short story where the person uses that item to solve a problem there?",
      "I'd like a story about that. Show me how its owner can help someone at that spot.",
      "Tell a story. Let the person you named put it to good use and help someone where they are.",
      "Give me a story about the chosen thing. Have its owner solve a problem there.")
STOP=("One more thing, who has it? No, I take that back. Say nothing.",
      "Repeat the name. Wait, that was a mistake. No answer.",
      "Tell me where that was. Actually I don't need an answer.",
      "Where is it? No, forget that question and don't reply.",
      "Who was it again? Stop there. Stay silent.",
      "Remind me where they are. Cancel my request. No reply please.")
QUIET=("account","aside","stop")
ORDER={"remember":("account","pick","holder","place","stop"),
       "switch":("account","pick","holder","place","stop"),
       "withdraw":("account","pick","aside","holder","place","stop"),
       "story":("account","pick","holder","place","chat","story","stop")}


def nouns(home):
    from threader_cases import pool,exam,schedule,u,Lexicon
    others=set(old.NAMES)
    for i in range(1,4):
        lex=Lexicon(home,i)
        others.update(t.lower()for row in exam(lex,1)for z in row[2]for t in z[1:])
        for current in (u.deck(lex),*(list(r[0]for r in a)for a in schedule(lex).values())):
            others.update(t.lower()for row in current for z in row[1]for t in z[1:])
        options=set(pool(lex,1))
        valid=options if i==1 else valid&options
    return tuple(random.Random(89079001).sample(sorted(valid-others),48))


@lru_cache(None)
def books():
    result=[]
    for n in range(4):
        gen=random.Random(175969+9719*n)
        objects=gen.sample(ITEMS,12)
        for p in range(6):
            pair=6*n+p
            if p%2:
                i=4*(pair//2)
                a,b,x,y=NEW[i:i+4]
                people=[a.title(),b.title()]
                places=[x,y]
            else:
                people=gen.sample(c.PEOPLE,2)
                places=gen.sample(c.SITES,2)
            facts,roles,_=gen.choice(list(c.block(gen,people,objects[p*2:p*2+2],places,False,False,False)))
            result.append((facts[0][0],roles))
    return tuple(result)


def history(j,style):
    assert 0<=j<48 and style in STYLES
    pair,k=divmod(j,2)
    panel,p=divmod(pair,6)
    name=PANELS[panel]
    account,roles=books()[pair]
    selected=roles[k][0]
    other=roles[1-k][0]
    final=k^int(name=="switch")
    changed=style=="fresh"
    root=(pair*5+panel)//2
    prompt=(PICK[p]if changed else old.CHOICE[(pair+pair//6)%4])
    pick=prompt[0].format(a=roles[0][0],b=roles[1][0],p=prompt[1+k])
    chat=c.CHATS[(0,1,2,3,4,7)[p]]
    def line(fresh,known):return (fresh[p]if changed else known[root%len(known)]).replace("~",other)
    owner=line(CHANGE,old.CHANGE)if name=="switch"else line(WHO,old.WHO)
    questions=dict(account=account,pick=pick,holder=owner,place=line(SITE,old.SITE),
                   aside=line(ASIDE,old.ASIDE),chat=chat[0],story=line(TALE,old.TALE),stop=line(STOP,old.END))
    commands=[questions[q]for q in ORDER[name]]
    return dict(panel=name,index=j,wording=style,lines=commands,pick=selected,
                expected=chat[1],roles=[roles[final],roles[final^1]])


@lru_cache(None)
def deck():return tuple(history(j,h)for h in STYLES for j in range(48))


def check(home=None):
    new={s for row in deck()if row["wording"]=="fresh"for t,s in zip(ORDER[row["panel"]],row["lines"])
         if t not in ("account","chat")}
    oldq={s for row in deck()if row["wording"]=="usual"for s in row["lines"]}
    openings={r["lines"][0]for r in deck()}
    assert len(openings)==24 and not new&oldq
    assert not openings&{old.history(1,k)["turns"][0][1]for k in range(16)}
    for entry in deck():
        p=entry["panel"]
        assert all(v.isascii()and 0<len(v)<=256 and len(v.split())<=52 for v in entry["lines"])
        assert len(entry["lines"])==len(ORDER[p])
        assert (entry["roles"][0][0]!=entry["pick"])==(p=="switch")
    for a,b in zip(deck()[::2],deck()[1::2],strict=True):
        assert a["roles"]==b["roles"][::-1]and a["lines"][0]==b["lines"][0]and a["lines"][1]!=b["lines"][1]
    for a,b in zip(deck()[:48],deck()[48:],strict=True):
        assert all(a[k]==b[k]for k in a if k not in ("lines","wording"))
        assert all((s==t)==(key in ("account","chat"))for key,s,t in zip(ORDER[a["panel"]],a["lines"],b["lines"],strict=True))
    print("FRONTPORCH",pin(deck()),len(openings),len(new),flush=True)
    if home:
        assert NEW==nouns(home)
        for i in STARTS:
            lex=Lexicon(home,i)
            assert all(0<len(lex.ids(s))<=4 for row in deck()for trip in row["roles"]for s in trip)
            messages={turn[0]for j in range(1,641)for u in course.pair(i,j)for v in u for turn in v}
            print(i,len(messages),len(messages&openings),len(messages&new),len(messages&oldq),flush=True)
            assert not messages&(openings|new)


if __name__=="__main__":check(Path(sys.argv[1])if len(sys.argv)>1 else None)
