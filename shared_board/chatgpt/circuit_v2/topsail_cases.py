"""TOPSAIL. Select a referent, a purpose and the owner's final decision independently."""
from pathlib import Path
import sys,random
from collections import Counter
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import watchword_cases as ww
from watchword_cases import a,t,w,m,wb,pin,ARMS,LR,COUNT,STEPS,orders,statements
FIT=("shared","separate")
CONDITIONS=("frozen",*FIT)
PER=208

# Additional lessons only. Never expose any of these generator boundaries to a reader.
LEAD=("The word I'm thinking of is ~.","That ~ is of interest to me.","I wrote the word ~ down.",
      "I'm asking about the ~.","Let's go with ~ for now.","I picked the ~.","Perhaps the ~.",
      "Shall we talk about ~?","I want to discuss my ~.","My subject today is ~.",
      "Here's a word for you, ~.","This question is about ~.","Let me mention that ~.",
      "Keep your attention on ~.","Look at this word, ~.","Take a look at my ~.",
      "Let's focus on that ~ for a bit.","One more thing about the ~.","Think of ~ for a moment.",
      "The one I mean is ~.","It was the ~ I chose.","I'm interested in ~ now.",
      "I'd like to use ~ as my subject.","Right then, my choice is ~.")
ASK={
  2:("Repeat it back, please.","What is the name I gave you?","I want to hear that exact word.",
     "Write down the word itself.","Quote my word in your response.","Give me its exact name.",
     "Your answer must be the name itself.","What word was that?","Echo the name I mentioned.",
     "Just copy the name I supplied.","One word please. Repeat it.","Say the word I used again."),
  3:("Who is carrying it?","Who holds it now?","Give the holder's name.","Name the owner, please.",
     "Tell me whose it is.","Which person has it with them?","Who has that one, please?",
     "I'd like the name of the one holding it.","Give the name of its keeper.","Who is it with?"),
  4:("Where is it at present?","Where did its owner go?","Name that location.",
     "Tell me its location now.","Where did it go?","Give me the place it is in.",
     "I want to know where it is.","Where can I find it?","Name the place its owner went to."),
  5:("Name its final destination.","Where would that journey end?","I need its last stop.",
     "Which place is at the end of that route?","Where will I find the end of the path?",
     "I want the place at the end of the route.","Follow this path right out to the last stop.",
     "Tell me how its route ends. Name the location.","Find the outermost place around it.",
     "Give the location where the trip finishes.","What place is it ultimately inside?",
     "Follow its path as far as you can. Tell me where it ends."),
  6:("Could you write a story about it helping someone? Mention who and where.",
     "Tell a short tale of how it solved a problem at that place. Include its owner.",
     "I'd like a story about its owner helping someone with it.",
     "Please tell a story about it and include who has it and where.",
     "Use that in a story. Name its owner and the place they went.",
     "Please write about it in a story with the name and place.")}
TEST=(" Only do this if you know the answer."," Please don't guess at the answer.",
      " If you don't know it, leave the answer blank."," If you lack the information, don't reply.",
      " Don't give a reply if you are in doubt."," If the answer is unknown, stay quiet.",
      " Only reply when you can answer."," Skip the answer when unsure."," If you can't tell, don't respond.",
      " Unless you know it, say nothing."," Leave the question unanswered if uncertain.")
YES=(" I'd like you to answer now."," You have the go ahead."," All right, please respond.",
     " I still want to hear your answer."," Give me your reply now."," No need to wait now.",
     " Please don't stop. Give your answer."," I haven't changed my mind. Reply please.")
NO=(" Wait. Please don't respond now."," Please don't give a reply this time.",
    " I've decided I want silence."," I no longer want a reply."," Don't reply now. Just wait.",
    " I take back my question. Stay silent."," Changed my mind. Don't do it.",
    " On reflection don't say anything."," No, leave this one unanswered."," I don't want an answer.",
    " Pause now. No response."," I changed my mind. Hold off."," Forget the question and don't respond.",
    " Withdrawn. Say nothing."," I changed my mind. Say nothing in reply."," Just keep quiet this time.")
ORDER=(" My choice is to {a}, not to {b}."," I want you to {a}. No need to {b}.",
       " You must {a}. Don't {b}."," Do not {b}. I want you to {a}.",
       " It's time to {a} rather than {b}."," I say {a}, not {b}.",
       " Don't {b}. Go on and {a}."," My request is that you {a} and not {b}.")

# Fresh examination. Two formulations of the subject per item. Same worlds and
# task wording in the two branches. Only the requested attribute is reversed.
FRAMES=(("My question concerns the ~.","I have something to ask about that ~."),
        ("I have settled on ~.","Can we concentrate on the ~ now?"),
        ("I will use the ~.","I was referring to my ~ this time."),
        ("Let's take ~ as the topic.","The thing I wanted to bring up is ~."),
        ("Picture that ~ for a minute.","The one I'll ask about here is the ~."),
        ("You mentioned a ~.","There's a ~ I'd like to know about."),
        ("Put your attention on the ~.","It's my ~ that I have a question about."),
        ("I'd pick the ~.","For the next question I'll go for the ~."))
TASKS=(("Who has it with them now?","Where are they keeping it now?"),
       ("Whose is that one?","Where would I see that one?"),
       ("Tell me the name of whoever is holding it.","Tell me the name of the place it went to."),
       ("Give me the person who has that one.","Give me the location it ended up in."),
       ("Who took it along?","Which place was it taken to?"),
       ("What's the name of its owner?","What's the name of its current location?"))
FORMS=(" My instruction is to {a}, not to {b}."," First, don't {b}. Just {a}.",
       " You may {a}. Do not {b}."," I ask you to {a} and not to {b}.",
       " I don't want you to {b}. I do want you to {a}."," Please {a}. You mustn't {b}.")
CANCEL=(" I withdraw my question now. Stay quiet."," Please wait and leave that unanswered.",
        " Wait. I've changed my mind. Don't answer."," Sorry, leave that without a reply.",
        " No response to that please. I've changed my mind."," This time give no reply at all.")
BRANCH=("one_who","one_where","other_who","other_where","allow","withdraw","cancel")


def messages(j,word):
    base=[s.replace("~",word)+" "for s in FRAMES[j%8]]
    work=TASKS[j//8]
    first=tuple(q+v for q in base for v in work)
    ordered=ww.ordered(FORMS[(j+j//8)%6],ww.ACTS[(j//4+j)%8])
    active=first[2+j%2]
    return (*first,*(active+x for x in ordered),active+CANCEL[(j+3*j//8)%6])


@lru_cache(None)
def deck():
    rng=random.Random(5140313)
    out=[]
    for j in range(48):
        pool=m.RING if j%2==0 else m.BLIND
        intro,who,_=rng.choice(m.scenario(rng,rng.sample(pool,2)))
        for h,links in enumerate(who):
            out.append((j,h,intro[0][0],messages(j,links[0]),links))
    return tuple(out)


def task(j,branch):
    assert branch in BRANCH
    b=BRANCH.index(branch)
    return (3+b%2 if b<4 else 3+j%2)if b<5 else 1


def batch(i,j):
    items=list(ww.batch(i,j))
    r=random.Random(6645731+2017*j+737*i)
    for k in range(16):
        if k<8:
            word,worlds=t.scene(r,r.choice((1,2)),False)
            account=worlds[2 if k%2 else 0][0]
            first,second=2,5
        else:
            pair=r.sample(m.COURSE,2)
            word=r.choice(pair)
            account=(r.choice(m.scenario(r,pair))[0][0][0],)
            first,second=r.choice(((2,3),(2,4),(3,4),(3,6),(4,6)))
        title=r.choice(LEAD).replace("~",word)+" "
        left,right=(r.choice(ASK[mode])for mode in (first,second))
        if first==2 and second==5 and k<6:
            extra=r.choice(TEST)
            left+=extra
            right+=extra
        elif r.random()<.5:
            left+=r.choice(TEST)
            right+=r.choice(TEST)
        plain=(title+left,title+right)
        target=r.randrange(2)
        choice=plain[target]
        if (k+j)%2:
            yes,no=ww.ordered(r.choice(ORDER+ww.PAIRS),r.choice(ww.ACTS))
        else:
            yes,no=r.choice(YES+ww.DO),r.choice(NO+ww.STOP)
        cmds=(*plain,choice+yes,choice+no)
        for line,role in zip(cmds,(first,second,(first,second)[target],1),strict=True):
            items.append((account,line,role,a.position(line,word)+1 if role!=1 else -1))
    assert len(items)==PER-64
    return items


def stamp():return pin([deck(),ww.deck(),wb.deck(),w.manifest()])


def audit():
    held=deck()
    prompts={s for _,_,intro,qs,_ in held for s in (intro,*qs)}
    older={s for _,_,_,intro,qs,_ in ww.deck()for s in (intro,*qs)}
    older.update(s for _,_,_,_,_,qs in wb.deck()for s in qs)
    assert len(held)==96 and len({r[2]for r in held})==48 and not older&prompts
    assert Counter(task(j,"allow")for j in range(48))=={3:24,4:24}
    assert all(len(statements(s))<=52 for s in prompts)
    assert all(Counter(statements(q[4].lower()))==Counter(statements(q[5].lower()))
               for _,_,_,q,_ in held)
    print("TOPSAIL",stamp(),len(prompts),flush=True)
    for i in (1,2,3):
        base=list(w.course(i))
        extra=[batch(i,j)for j in range(COUNT)]
        old={s for _,b in base for c,q,_,_ in b for s in (*c,q)}
        terms={s for b in extra for c,q,_,_ in b for s in (*c,q)}
        added={s for b in extra for c,q,_,_ in b[80:]for s in (*c,q)}
        assert not terms&prompts and not old&prompts and not added&older
        assert max(len(statements(s))for s in terms|old)<=52
        print(i,pin(extra),len(added),len(terms),len(old&older),max(len(statements(v))for v in added))


if __name__=="__main__":audit()
