"""THREADER2. Replace only the four backward-reference lessons in each batch."""
from pathlib import Path
import sys,re,random
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import threader_cases as earlier
from threader_cases import (u,c,ARMS,FORMS,BRANCH,STEPS,COUNT,BATCH,pattern,pin,Lexicon,probe,schedule,
                            exam,tagged)
CUE=("it","it","that","that one","the same item","the thing","that thing","this one",
     "the one you chose","this","the same one","that item","that object there","the selected one")
START=("Next. ","I meant to ask. ","Just to check. ","Please tell me. ","One more question. ",
       "Let me ask. ","And now. ","Next question. ","","")
TAIL=(""," please"," again"," now"," for me"," today"," at the moment")
EXTRA=(
    ("Who was carrying ~?","Who was seen with ~?","Which of them has ~?","Who held on to ~?",
     "Who did I give ~ to?","Who is in charge of ~?","Which person still has ~?",
     "Who is responsible for ~?","Who would I find with ~?","Who is taking ~?",
     "What person carries ~?","Who went there with ~?","Who looks after ~?"),
    ("In which place is ~?","Where is ~ located?","At what location can I get ~?",
     "Where would ~ be?","Where have they put ~?","And where did they leave ~?",
     "What place do they have ~ in?","Name the site for ~.","What is the location for ~?",
     "Which of those places has ~?","Where should I find ~?","Where did they move ~ to?",
     "Tell me at what place to look for ~."))
# These naturally phrased pairs are frozen independently of fit and mix harder
# indirect questions with direct ones. Both roles in each pair have identical
# reference conditions, with no labels or alternatives entering inference.
BLIND=(
   ("Who went off with ~?","Where did ~ end up?"),
   ("Which person has kept ~?","Which place did ~ reach?"),
   ("Give me the name of the person keeping ~.","Give me the name of the place holding ~."),
   ("Who should I contact to get ~?","Where should I head to get ~?"),
   ("Would you tell me who has ~?","Would you tell me where to find ~?"),
   ("I'd like to know who is holding ~.","I'd like to know the whereabouts of ~."),
   ("May I ask who has ~ now?","May I ask where ~ is now?"),
   ("Which one of them took ~ along?","Which site did they take ~ along to?"),
   ("I'm after the person with ~. Name them.","I'm after the location of ~. Name it."),
   ("Do you recall who has ~?","Do you recall where ~ is?"),
   ("Can you name whoever is carrying ~?","Can you give the place I would see ~?"),
   ("Whom did they trust with ~?","Where can ~ be seen?"),
   ("And the person who has ~ is called what?","And what is the place with ~ called?"),
   ("Can I have a name for whoever has ~?","Can I have the location for ~?"),
   ("Remind me who is minding ~.","Remind me where they went with ~."),
   ("What is the name of the one keeping ~?","In what location are they holding ~?"),
   ("Who is the person you mentioned with ~?","What is the place you mentioned for ~?"),
   ("Who can I ask for ~?","Where can I go for ~?"),
   ("Whose job is it to look after ~?","What is the place that has ~?"),
   ("Just the name please. Who took ~?","Just the place please. Where is ~?"),
   ("Quick question. Who is carrying ~?","Quick question. Where can they find ~?"),
   ("Tell me again who took ~ away.","Tell me again where they keep ~."),
   ("Do you remember who has ~?","Do you remember where they have ~?"),
   ("Who ended up with ~ in their hands?","Where have they gone with ~?"))
SAMPLES=("it","that particular one","that object","the one we picked out","that same thing","the item we chose")
UNSEEN=("book","bell","spoon","radio","box","scarf","bottle","plate","fork","button","shoe","basket")


def samples(i):
    r=random.Random(3801407+i*131)
    for batch in earlier.samples(i):
        new=list(batch)
        for t in (0,1):
            live=[j for j,(q,a,y)in enumerate(batch)if y==0 and a==t+3]
            pair=next((q,y)for q,a,y in batch if a==3+t and y>0 and
                       (q in {f.replace("~",item)for f in u.EXTRA[t]+u.base.ASK[t]for item in c.ITEMS}))
            q,y=pair
            item=pattern.findall(q)[y-1]
            # Pair a direct question with its deictic variant. The shortest
            # possible forms always get a preface to protect the held questions.
            alt=re.sub(r"\b(?:(?:that|this|my|the) )?"+re.escape(item)+r"\b",r.choice(CUE),q,count=1)
            assert q!=alt
            if q.startswith("Whose "):alt="Whose is "+alt[6:-len(" is this?")]+"?"
            if q.startswith("Who has ") or q.startswith("Give me the current place for "):
                alt=EXTRA[t][0].replace("~","that one")
            lead=r.choice(START[:8])if len(pattern.findall(q))<5 or r.randrange(3)==0 else ""
            option=r.choice(EXTRA[t]).replace("~",r.choice(CUE))
            option=r.choice(START)+option[:-1]+r.choice(TAIL)+option[-1]
            r.shuffle(live)
            for j,v in zip(live,(lead+alt,option),strict=True):
                if v in earlier.LAST[t]:v=START[0]+v
                new[j]=tagged(v,3+t)
        assert sum(a!=b for a,b in zip(new,batch))==4
        assert all(a[1:]==b[1:]for a,b in zip(new,batch))
        yield tuple(new)


def extra():
    turns=[]
    for k,pair in enumerate(BLIND):
        for j,implicit in enumerate(SAMPLES):
            for label,word in enumerate((implicit,"the "+c.ITEMS[(j+k)%12],"the "+UNSEEN[(j+k)%12])):
                for t,form in enumerate(pair):
                    if label==0:line=tagged(form.replace("~",word),t+3)
                    else:line=tagged(form.replace("~",word),t+3,word[4:])
                    turns.append((k,j,label,t,*line))
    assert len(turns)==864==len(set(q[4]for q in turns))
    return turns


def audit(home):
    settings=extra()
    for i in (1,2,3):
        lex=Lexicon(home,i)
        work=list(samples(i))
        counts=defaultdict(set)
        for batch in work+list(earlier.samples(i)):
            for text,y,t in batch:counts[text].add((y,t))
        assert all(len(x)==1 for x in counts.values())
        held=set()
        for group in schedule(lex).values():
            for (intro,roles),trials in group:
                held.add(intro)
                for prompt,t,tests in trials:
                    held.add(prompt)
                    for lines in tests.values():held.update(lines)
        assert len(held)==351 and not counts.keys()&held
        independent={q[4]for q in settings}
        assert not (independent&held or independent&counts.keys())
        for s in [*counts,*independent,*held]:
            assert 0<len(pattern.findall(s))<=52 and 0<len(lex.ids(s))<224
        print(i,len(set(s for a in work for s,y,t in a)),pin(work))
    print(pin(settings))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    audit(Path(sys.argv[1]))
