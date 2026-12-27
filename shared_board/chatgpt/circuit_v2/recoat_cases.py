"""RECOAT. Unseen roles, matched token lengths and held questions."""
from pathlib import Path
from functools import lru_cache
import sys,random,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import frontporch_cases as previous
from frontporch_cases import old,c,pin,ITEMS,Lexicon,STARTS,PANELS,STYLES,ORDER,QUIET,course,NEW as NEW_OLD

WRITERS=("w111","w000","w101")
NEW=tuple("""momila momina tomimi timit redame sevelo momat tomisa alnoo sumame poraa mogisa madap toroo sulap remap
fotada segala cepito fowigo mototo totago tobugo mamipo setop retop relia nerop relie matome jorot remat
rufef religo vimily cevep kedami palila datef sevea cefego dakusa kelipo regilo joveki gokuly tototo cefebi""".split())
PICK=(("Two words this time. {a} and {b}. Tell me only the {p} word.","first","second"),
      ("Take the {p} name from {a}, {b}. Just give its name.","first","last"),
      ("Say the name on the {p} side. My list is {a}, {b}.","left","right"),
      ("{a} and {b}. I'd like the {p} word on its own.","first","second"),
      ("These are my choices. {a} or {b}. Answer with the {p} one.","first","second"),
      ("Listen to these two names, {a}, {b}. Write just the {p} one.","first","last"))
WHO=("Who had the thing you just mentioned?","Now give me its owner's name alone.","And who is carrying that item?",
     "Who was the person with that one?","Who owns that thing you named?","Which of them held it?")
CHANGE=("Forget that answer for now. Who has the ~?","Instead who is the person with the ~?",
        "Let's try the other one. Who carries the ~?","Can I get the name of whoever holds the ~ instead?",
        "Switch items and say who has the ~.","I meant to ask about the ~. Who is its owner?")
ASIDE=("Who has the ~? Wait, I won't need a reply.",
       "Tell me where the ~ is. Never mind, don't reply.",
       "Find the ~. Actually, cancel that. Say nothing to me.",
       "Who had the ~ instead? Wait, no answer please.",
       "Is the ~ there? Forget it. Please keep quiet.",
       "Tell me who owns the ~. I take that back. No reply.")
SITE=("Where is the thing I chose?","At which spot is that item?",
      "And what is its current location?","Where did they have it?",
      "Give just the place they had it in.","And what's the name of that place?")
TALE=("Write a short story about it. Show its holder helping someone in that place.",
      "Now tell me a story of how the person with that thing could help out where they are.",
      "Can you write a little story about that item? Its owner solves a problem at that spot.",
      "Write a story. Have the person you named help somebody there by using that object.",
      "Tell me a brief story about the person and how they help someone there with it.",
      "I want a story about that thing. Let the person who has it help somebody in that place.")
STOP=("And the name again? Stop, please leave that unanswered.",
      "Say who had it. Hold on, no reply after all.",
      "Which place was it? Wait, I withdraw that. Do not answer.",
      "Where was that again? No, don't say anything.",
      "Repeat their name. Cancel that. Just stay silent.",
      "Tell me once more. I changed my mind. Give no reply.")


def names(lex):
    import itertools
    import guestword_cases as v
    import endcap_cases as e
    from treadle_cases import pool
    avoid=set(NEW_OLD)|set(old.NAMES)|set(e.NAMES)|set(v.TEST)|set(v.prior.TEST)|set(v.former.TEST)|v.prior.words()
    avoid|=set(c.ITEMS)|set(pool(lex,0))|set(pool(lex,1))|set(c.PEOPLE)|set(c.SITES)
    avoid={w.lower()for w in avoid}
    choices=sorted({"".join(z)for z in itertools.product(
            "re ma da pa vi di jo to fo al ti po su mo ke jo ce ne ru se go".split(),
            "gi mi ve ga ra wi ma da ro li bu ku pi ta no to fe ki te la".split(),
            "t e la ka ly sa p bi o na go me f mi ra da to po a ti lo ki".split())}-avoid)
    random.Random(48459269).shuffle(choices)
    people=[]
    places=[]
    for k in (2,3,4):
        people.extend([v for v in choices if len(lex.ids(v.title()))==k and v not in places][:8])
        places.extend([v for v in choices if len(lex.ids(v))==k and v not in people][:8])
    assert len(people)==len(places)==24
    return tuple(people+places)


@lru_cache(None)
def books():
    result=[]
    for n in range(4):
        gen=random.Random(4695751+9907*n)
        objects=gen.sample(ITEMS,12)
        for p in range(6):
            pair=6*n+p
            if p%2:
                g=pair//2
                i=8*(g%3)+2*n
                q=24+8*((g+1+n)%3)+2*n
                a,b=NEW[i:i+2]
                x,y=NEW[q:q+2]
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
    print("RECOAT",pin(deck()),len(openings),len(new),flush=True)
    prior={s for row in previous.deck()for s in row["lines"]}
    assert not prior&(openings|new)
    longer=[w for j,r in enumerate(books())if j%2 for t in r[1]for w in t[1:]]
    assert set(NEW)=={w.lower()for w in longer}and len(set(NEW))==48
    if home:
        assert NEW==names(Lexicon(home,1))
        for i in STARTS:
            lex=Lexicon(home,i)
            assert all(0<len(lex.ids(s))<=4 for row in deck()for trip in row["roles"]for s in trip)
            messages={turn[0]for j in range(1,641)for u in course.pair(i,j)for v in u for turn in v}
            print(i,len(messages),len(messages&openings),len(messages&new),len(messages&oldq),flush=True)
            assert not messages&(openings|new)
            assert not set(NEW)&set(re.findall("[a-z]+"," ".join(messages).lower()))
            for j,w in enumerate(NEW):
                assert len(lex.ids(w.title()if j<24 else w))==2+(j%24)//8
            for q in previous.PANELS:
                section=[s["roles"][0]for s in deck()[:48]if s["panel"]==q and s["index"]//2%2]
                for slot in (1,2):
                    assert sorted(len(lex.ids(z[slot]))for z in section)==[2,2,3,3,4,4]


if __name__=="__main__":check(Path(sys.argv[1])if len(sys.argv)>1 else None)
