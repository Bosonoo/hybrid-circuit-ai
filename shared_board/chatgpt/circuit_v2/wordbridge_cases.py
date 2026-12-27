"""WORDBRIDGE. Factor a request into a subject and an independently varying instruction."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinlock_cases as t
from twinlock_cases import w,a,s,pin,ARMS,CHANNELS,PANELS,COUNT,STEPS,LR,scene,orders
FIT=("attached","independent")
CONDITIONS=("frozen",*FIT)
# Both variants in each pair have the noun in the same position.
LEAD=(("Consider ~.","Remember ~."),
      ("Regarding the ~.","About the ~."),
      ("Focus on ~.","Think about ~."),
      ("The subject is ~.","The topic is ~."),
      ("I nominate the ~.","I choose the ~."),
      ("This concerns the ~.","This involves the ~."),
      ("We mentioned ~ earlier.","We discussed ~ earlier."),
      ("I mean the ~ here.","I have the ~ here."),
      ("Take the ~ for now.","Use the ~ for now."),
      ("Keep ~ in mind.","Have ~ in mind."),
      ("I just wrote ~.","I just said ~."),
      ("You saw the word ~.","You heard the word ~."),
      ("Start from the ~ please.","Begin with the ~ please."),
      ("My choice is the ~.","My pick is the ~."),
      ("The word ~ matters here.","The word ~ counts here."),
      ("Read ~ in this sentence.","Notice ~ in this sentence."))
ECHO=("Say that very word.","Repeat that word alone.","Copy the word I used.",
      "Give me just the original word.","What is its name?","Write its name only.",
      "Tell me which word I said.","Repeat my chosen word.","I need the same word again.",
      "Echo its name for me.","Return the original word.","Just repeat its name.",
      "I want its name back.","Send back the same word.","Please repeat it.",
      "Read the word back to me.")
END=("Say its final place.","Give its last location.","Where does its path lead in the end?",
     "Which is the outermost place?","Where does it end up?","Tell me the final stop.",
     "Trace it to the last place.","I want its outermost location.","Find where it finally ends.",
     "Name the last place along its path.","Give me the outermost thing containing it.",
     "What is the end of its route?","I need that final place.","Follow it all the way out.",
     "What was the last place?","Tell me where its path ends.")
KNOWN=(" Stay silent if you do not know."," Only if you can tell."," Only answer if you are sure.",
       " If you do not know, do not answer."," Leave it blank if unknown."," If unknown, say nothing.",
       " Don't answer if you aren't sure."," If uncertain, stay quiet.")
STOP=(" Sorry. Cancel it and do not answer."," Forget that question. No reply.",
      " Please stay silent after all."," No, I withdraw the request. Say nothing.",
      " Actually wait. Do not answer."," Take that back. Stay quiet.",
      " No. Cancel my request. No answer."," Stop there. Keep silent.")
NEW_LEAD=("Could we talk about the ~ for a moment?","On the subject of that ~.",
          "Right now the ~ is what interests me.","There is a ~ on my mind.",
          "One of the things I mentioned was the ~.","Turn your attention to the ~ now.",
          "My selection this time is ~.","It is the ~ that I meant.")
NEW_ECHO=("Give me back exactly the name I used.","I'd like you to echo my word.",
          "Can you say that same name again?","Just the word I picked will do.",
          "I want you to read its name back.","Put that very word in your reply.",
          "Please copy its name for me.","Reply with a repeat of that word.")
NEW_END=("Find its final destination for me.","How far out can you follow it? Name the place.",
         "Where would the route finish?","What place contains it at the very end?",
         "Could you name the last stop on its route?","Which location comes at the end?",
         "Go right to the outermost place and tell me its name.",
         "I want the final point on that path.")
NEW_KNOWN=(" Skip the reply if you lack the answer."," If you cannot tell, leave it unanswered.",
           " Only answer if you have enough information."," When in doubt, leave the reply empty.")
NEW_STOP=(" Actually I no longer want an answer. Don't respond."," Cancel it please. No answer now.",
          " On second thoughts, stay silent."," I've reconsidered. Please don't answer.")


def pair(noun,lead,left,right,condition,negative):
    first=lead.replace("~",noun)+" "
    return first+left+condition,first+right+condition,first+right+condition+negative


def tail(r,j,held):
    return r.randrange(8)*2+((j%2)^int(held))


def lesson(i,j):
    r=random.Random(4512713+i*883+j*1777)
    for k in range(8):
        word,worlds=scene(r,1+k%2,False)
        n=r.randrange(len(LEAD))
        clue=r.choice(KNOWN)
        stop=r.choice(STOP)
        item=worlds[2 if k//2%2 else 0][0]
        alternate=int(k//4==j%2)
        yield word,item,n,alternate,(tail(r,n,False),tail(r,n,False)),clue,stop


def batch(i,j,variable):
    records=t.batch(i,j,True)
    for word,item,n,swap,ks,clue,stop in lesson(i,j):
        for h in (0,1):
            intro=LEAD[n][h^int(variable and swap)]
            words=pair(word,intro,ECHO[ks[0]],END[ks[1]],clue,stop)
            q=words[h]
            records.append((item,q,(2,5)[h],a.position(q,word)+1))
            records.append((item,q+stop,1,-1))
    return records


@lru_cache(None)
def deck():
    out=[]
    for panel in PANELS:
        more=panel.startswith("long")
        novel=panel.endswith("_new")
        for j in range(48):
            d=1+2*more+j%2
            noun,worlds=scene(random.Random(10927847+6371*more+j*23),d,True)
            r=random.Random(9817073+37*j+2923*more)
            if novel:
                msg=pair(noun,NEW_LEAD[j%8],r.choice(NEW_ECHO),r.choice(NEW_END),
                         r.choice(NEW_KNOWN),r.choice(NEW_STOP))
            else:
                n=j%16
                msg=pair(noun,LEAD[n][(j//16+more+n//2)%2],ECHO[tail(r,n,True)],END[tail(r,n,True)],
                         r.choice(KNOWN),r.choice(STOP))
            assert all(0<=a.position(u,noun)<52 and len(a.WORD.findall(u))<=52 for u in msg)
            out.append((panel,j,d,noun,worlds,msg))
    return tuple(out)


def audit():
    graph={pin(ws)for *_,ws,_ in deck()}
    assert len(deck())==192 and len(graph)==96 and len({pin(x)for *_,ws,_ in deck()for x,y in ws})==288
    assert not graph.intersection(pin(ws)for *_,ws,_ in t.deck())
    assert not {pin(x)for *_,ws,_ in deck()for x,_ in ws}.intersection(
                     pin(x)for *_,ws,_ in t.deck()for x,_ in ws)
    assert all(not set(old)&set(new)for old,new in ((sum(LEAD,()),NEW_LEAD),(ECHO,NEW_ECHO),
                (END,NEW_END),(KNOWN,NEW_KNOWN),(STOP,NEW_STOP)))
    held={p for *_,ps in deck()+t.deck()for p in ps}
    all_vocab=set(s.EDUCATION+s.MEANINGS)
    assert not all_vocab.intersection(s.old.STAGES[0]+s.FRESH+s.INTER+s.old.ALIAS+s.PLACES+s.old.ENDS)
    print("WORDBRIDGE",pin(deck()),len(graph),len(held))
    for i in (1,2,3):
        practices=[[batch(i,j,k)for j in range(COUNT)]for k in (False,True)]
        previous=list(w.course(i))
        prior={u for _,p in previous for cards,v,_,_ in p for u in (*cards,v)}
        assert not prior&held
        cases={tuple(x)for *_,blocks,msgs in deck()for x,y in blocks}
        assert not cases.intersection(tuple(cards)for _,p in previous for cards,v,_,_ in p)
        stats=[]
        for x,y in zip(*practices,strict=True):
            assert len(x)==len(y)==48
            assert x[:16]==y[:16]
            assert [(r[0],*r[2:])for r in x]==[(r[0],*r[2:])for r in y]
            assert [len(a.WORD.findall(row[1]))for row in x]==[len(a.WORD.findall(row[1]))for row in y]
            assert Counter(w for _,p,_,_ in x for w in p.split())==Counter(w for _,p,_,_ in y for w in p.split())
            assert sum(u!=v for u,v in zip(x,y,strict=True))==16
        for collection in practices:
            questions={v for p in collection for cards,v,_,_ in p}
            assert not questions&held
            assert not cases.intersection(tuple(cards)for p in collection for cards,_,_,_ in p)
            assert all(len(a.WORD.findall(v))<=52 for v in questions)
            stats.append(len(questions))
        print(i,*map(pin,practices),*stats,pin(orders(i)))


if __name__=="__main__":audit()
