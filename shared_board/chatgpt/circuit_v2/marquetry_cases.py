"""MARQUETRY. Implicit instructions and role switching. All lessons synthetic."""
from pathlib import Path
import sys,random,itertools
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import threader2_cases as old
from threader_cases import c,pin,pattern,tagged,Lexicon,STEPS,COUNT
from latchkey_cases import OTHER,IMAGINED

ARMS=("mean","return","gru")
BATCH=48
GROUPS=("practice","wording","nouns","gap")
FITS=("earlier","mean","return","cut","gru")
RING=("rope","flute","kite","lamp","card","drum","camera","hat","map","blanket","whistle","clock")
assert set(RING)==set(c.ITEMS)
BLIND=("mirror","nebo","paint","kasim","carpet","nimat","hammer","pilat","pillow","vecho","pencil","sorun")
COURSE=RING+("bowl","phone","bag","chain","kettle","paper","candle","sock","glove","pin","shell","gizmo",
             "binko","ketna","fida","rovem","seti","mepon","loram","wovel","deto","fankil","misa","nupir")
LEARN=(
    ("Who has the ~?","Name the person with the ~.","Who has my ~ now?","Who is carrying the ~?",
     "What is the name of the person with the ~?","Who took the ~?","Please say who has the ~.",
     "Who owns that ~?","Who has the ~ with them?","Which person has the ~?"),
    ("Where is the ~?","Where did the ~ go?","Where can I find the ~?","Where is my ~ now?",
     "What is the place for the ~?","Tell me where the ~ is.","Please give me the place for the ~.",
     "Name the place for that ~.","Where is the ~ being kept?","Which place is the ~ in?"))
OTHERASK=(
    ("Who has the ~ right now?","Can you name the person with the ~?","Who is it that has the ~?",
     "Tell me who is carrying my ~.","Which person is carrying that ~?","Give the name of whoever has the ~."),
    ("Where is the ~ right now?","Can you name the place for the ~?","Where did they take the ~?",
     "Tell me where they put my ~.","Which place is that ~ in?","Give the place where I can find the ~."))
START=("","Two questions.","I have two questions.","Listen.","I have a pair for you.","Think about both.","Please read both.","Ready?")
FILL=("","","","And here is the other one.","Also,","Next.","And another question.","Now,")
KEY=("Answer only the # question.","Just answer the #.","I want the # answer.","Give me the # answer.",
     "Answer the # one.","Only answer the # one.","Reply to the # question.","The # question only please.",
     "Use the # one, not the %.","Answer the #, not the %.","Ignore the % and answer the #.",
     "Do not answer the %. Give me the # answer.","Please answer the #, forget the %.",
     "Choose the # one.","The % does not matter. Answer the #.","Just tell me the # answer.")
REWORD=("I only need the # answer.","Give me just the answer to the # question.",
        "Please answer the # question only.","Only the # one needs an answer.",
        "Choose the # and skip the %.","Ignore the % question. Just answer the #.",
        "I want the # one, not the %.","Do not answer the % one, answer the #.",
        "Just give the # answer please.","Answer the # one for me.","Let me have the # answer only.",
        "Skip the %, answer the # one.")
CANCEL=("Do not answer either.","Answer neither.","Do not reply to either question.",
        "Wait. Stay quiet.","Cancel both. No answer.","Say nothing.","Ignore both. Please do not reply.")
WITHDRAW=("I take both back. No reply.","Do not answer either one.","Forget both. Say nothing.",
          "Cancel those questions. Do not answer.","Never mind those. Stay quiet.","Neither please. No answer.")
GAP=("I nearly forgot what I was going to ask about next.",
     "There is still another detail for us to consider this evening.",
     "I have a different question in mind to go with that one.",
     "Please take a moment to read the rest of this message.")
RECALL=("Who has it at the moment?","Where is that one right now?")
MEMBERS=("left","right","swapleft","swapright","silence","name","site","priorname","priorsite")


def join(*a):return " ".join(x for x in a if x)


def testpair(k,raw):
    return (raw[k],raw[(k+1)%12])


def course_pairs():
    avoid={frozenset(testpair(k,RING))for k in range(12)}
    return tuple(a for a in itertools.permutations(COURSE,2)if frozenset(a)not in avoid)


def scenario(rng,items):
    people,places=rng.sample(c.PEOPLE,2),rng.sample(c.SITES,2)
    return list(c.block(rng,people,items,places,False,False,False))


def body(items,check,forms,begin,fill,rule,front,neg):
    # The distribution of roles and which item is mentioned first are independent.
    out=[]
    direction=("first","second")
    for flip in (0,1):
        two=tuple(forms[who^check].replace("~",items[who^flip])for who in (0,1))
        for which in (0,1):
            cmd=rule.replace("#",direction[which]).replace("%",direction[1-which])
            query=join(begin,cmd if front else "",two[0],fill,two[1],""if front else cmd)
            out.append(tagged(query,3+(which^check),items[which^flip]))
        if not flip:withdrawal=tagged(join(begin,two[0],fill,two[1],neg),1)
    return (*out,withdrawal)


def course(i):
    rng=random.Random(894721+571*i)
    pairs=course_pairs()
    for j,batch in enumerate(old.samples(i)):
        # Preserve six no-drive lines, four withdrawals, six selections and eight questions.
        grouped={a:[case for case in batch if case[1]==a]for a in range(5)}
        keep=[c1 for a,quota in enumerate((6,4,6,4,4))for c1 in rng.sample(grouped[a],quota)]
        rows=[]
        for line,y,key in keep:
            if y==0 or key<=0:pre=""
            else:
                words=[a for a in pattern.findall(line)if a in RING]
                word=pattern.findall(line)[key-1]
                assert word in words
                if len(words)<2:words.append(rng.choice([v for v in COURSE if v!=word]))
                # Supply an ordinary preceding account for part of rehearsal.
                rng.shuffle(words)
                pre=rng.choice(scenario(rng,words[:2]))[0][0][0]if rng.random()<.75 else ""
            rows.append((pre,line,y,key))
        for b in range(4):
            pair=rng.choice(pairs)
            intro=rng.choice(scenario(rng,pair))[0][0][0]
            forms=tuple(rng.choice(frame)for frame in LEARN)
            task=body(pair,rng.randrange(2),forms,rng.choice(START),rng.choice(FILL),
                      rng.choice(KEY),rng.randrange(2),rng.choice(CANCEL))
            for sample in task:rows.append((intro,*sample))
            pick=rng.randrange(2)
            act=rng.randrange(2)
            simple=forms[act].replace("~",pair[pick])
            avoid=rng.choice(("Ignore the ~.","Leave the ~ aside.","Forget my ~ for now.","Skip the ~.")).replace("~",pair[1-pick])
            detail=join(avoid,simple)if rng.randrange(2)else join(simple,avoid)
            rows.append((intro,*tagged(detail,3+act,pair[pick])))
        assert len(rows)==BATCH
        rng.shuffle(rows)
        yield rows


def deck():
    out=[]
    for g,label in enumerate(GROUPS):
        for k in range(12):
            pair=testpair(k,BLIND if g==2 else RING)
            people=random.Random(6714527+17*k).sample(c.PEOPLE,2)
            sites=random.Random(6714527+31*k).sample(c.SITES,2)
            history=c.block(random.Random(8711179+k),people,pair,sites,False,False,False)
            for v,(lines,roles,_)in enumerate(history):
                idx=4*k+v
                words=LEARN if g==0 else OTHERASK
                forms=(words[0][(k+v)%len(words[0])],words[1][(3*k+v+1)%len(words[1])])
                rule=KEY[(idx*7)%len(KEY)]if g==0 else REWORD[(k+v*3)%12]
                first=(k+v)%2
                front=(k+v//2)%2
                filler=GAP[v]if g==3 else ("","And,","Next.","Also,")[k%4]
                questions=body(pair,first,forms,START[(k+2*v)%len(START)],filler,rule,front,WITHDRAW[idx%6])
                direct=tuple(tagged("One question only. "+forms[a].replace("~",pair[first]),3+a,pair[first])for a in (0,1))
                prior=tuple(tagged("Please remember. "+s,3+a)for a,s in enumerate(RECALL))
                out.append((label,idx,lines[0][0],roles,first,front,(*questions,*direct,*prior)))
    return out


def validate(home=None):
    task=deck()
    assert not set(BLIND)&set(COURSE+OTHER+IMAGINED+old.UNSEEN)
    active={line for _,_,_,_,_,_,q in task for line,y,p in q}
    setups={r[2]for r in task}
    lengths=[]
    for label,idx,pre,roles,f,front,q in task:
        assert len(q)==9
        assert Counter((roles[r%2^(r//2)][0],r%2^f)for r in range(4))==Counter(
               (role[0],a)for role in roles for a in (0,1))
        assert [(role[0],a)for role in roles for a in (0,1)]!=[]
        for r,(s,y,p)in enumerate(q):
            lengths.append(len(pattern.findall(s)))
            assert 0<len(s)<=256 and lengths[-1]<=52
            if r<4:
                assert y==3+(r%2^f)and pattern.findall(s)[p-1]==roles[r%2^(r//2)][0]
    for i in (1,2,3):
        packets=list(course(i))
        assert len(packets)==COUNT and STEPS==6*COUNT
        seen={s for b in packets for _,s,y,p in b}
        before={pre for b in packets for pre,s,y,p in b}
        assert not active&seen,(i,sorted(active&seen)[:3])
        assert not setups&before
        agree={}
        for b in packets:
            for pre,s,y,p in b:
                assert agree.setdefault(s,(y,p))==(y,p)
                assert 0<len(pattern.findall(s))<=52
        if home is not None:
            lex=Lexicon(home,i)
            assert all(0<len(lex.ids(s))<224 for s in (seen|active|setups))
        print(i,len(seen),pin(packets))
    print("MARQUETRY",pin(task),len(active),len(setups),max(lengths))


if __name__=="__main__":
    validate(Path(sys.argv[1])if len(sys.argv)>1 else None)
