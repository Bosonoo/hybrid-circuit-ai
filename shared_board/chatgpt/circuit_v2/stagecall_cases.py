"""STAGECALL. Two interventions on the same account per example, only at training time."""
from pathlib import Path
import sys,random,hashlib
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from playhouse_cases import N,SLOTS,STEPS,Lexicon,pattern,ITEMS,c,p,event,bc,desk,pin,PICK,WHO,WHERE,REF,WRITE,STOP
ARMS=("local","request")
DEPTH=dict.fromkeys(ARMS,12)
TASKS=("single","reversal","unspecified","withdraw")
# Three descriptions of each of the three old practice problems.
NEEDS={
    "lamp":(("reading a letter","the dark room","print too faint for a visitor"),
            ("a fallen bird","a wooden toy","a small thing under a seat"),
            ("marks on stage","a dance rehearsal","dancers trying to find their spots")),
    "rope":(("a boat drifting away","a floating boat","a hook on a little toy"),
            ("a bucket down below","the pit","a bucket that cannot be reached"),
            ("the twins","carrying sticks","a bundle of sticks that keeps coming apart")),
    "drum":(("a dance lesson","losing the beat","the dancers out of step"),
            ("marchers in the last row","hearing a song","a song too faint at the back"),
            ("the parade","forgetting the bend","a turn the children forgot")),
    "camera":(("an unusual bird","the feathers","a bird that will soon fly away"),
              ("a singer who stayed home","missing rehearsal","a singer missing from a group"),
              ("a castle made of paper","the castle display","the end of a fair")),
    "blanket":(("a shivering puppy","the puppy","a dog curled up on the floor"),
               ("a wet visitor","rain at a concert","a coat soaked in a shower"),
               ("a baby kept awake","a windy day","a baby that cannot settle")),
    "map":(("a wrong turning","the road to the fair","a family looking for a turn"),
           ("the walking party","two paths","an argument among the walkers"),
           ("a friend far away","crossing town","a friend living on another street")),
    "flute":(("a singer going blank","the forgotten music","the beginning of a song"),
             ("the delayed band","the silent room","people waiting for a band to arrive"),
             ("a music student","hearing a melody twice","a student rehearsing a new tune")),
    "clock":(("the opening of a play","the actors","the time for the first song"),
             ("a bus trip","the bus departure","a worried passenger with a ticket"),
             ("a show for children","the nervous children","children unsure when to come out")),
    "card":(("a note before leaving","leaving a message","a friend about to go away"),
            ("guests without directions","finding the door","guests who missed the meeting place"),
            ("a boy greeting his sister","a sister returning","a boy preparing for a visit")),
    "kite":(("the family reunion","a meeting place","a family unable to find the right spot"),
            ("the wind","which way the air moves","the breeze over the grass"),
            ("friends in a crowd","the lost friends","friends who have lost sight of each other")),
    "hat":(("a visitor at a game","a sunny afternoon","sun in the eyes of a visitor"),
           ("a child by the water","a glare from the boats","sunlight coming off water"),
           ("a hot player","a break during the game","a player in need of shade")),
    "whistle":(("a delayed game","talking players","the opening of a game"),
               ("a missing dog","a dog walking off","a dog that got away"),
               ("children in a field","gathering everyone","children far apart in the grass"))}
LEAD=("Make a short story about the person carrying @. Include their place. ",
      "Have the owner of @ help someone in a story at their destination. ",
      "Write a tale about @, its owner and where they went. ",
      "Tell a short story where the person with @ solves a problem there. ",
      "Use @ to help in a story. Include the person and place. ",
      "I want a story about @. Say who has it and where. ")
ONLY=("Focus on %.","The trouble involves %.","Write about %.","Deal with %.",
      "Let the problem be %.","It should involve %.","Choose this topic. %.")
BOTH=("Make it about % instead of #.","I first wanted #. I now want %.",
      "Choose % and leave out #.","Forget # and write about %.",
      "Include %. Do not include #.","Skip #. Only use %.")
LATER=("Where did the person with the @ go? One word.","Give the location of the @ alone.",
       "What place is the @ at?","And where is the @? Just the place.",
       "Tell me where the @ went in one word.","Now give the place for the @.")


def assignment(i,j,g):
    r=random.Random(6173107+857429*i+337*j+53*g)
    things=r.sample(ITEMS,2)
    start,role,_=r.choice(list(c.block(r,r.sample(c.PEOPLE,2),things,r.sample(c.SITES,2),
                                        False,False,False)))
    key,person,site=role[0]
    a,b=r.sample(range(3),2)
    task="single"if g==0 else ("withdraw","reversal","unspecified","reversal")[j%4]
    # On one in four of the accounts the person has just asked about two
    # options. The earlier noun and the actual subject are not always first.
    name="the "+key
    if (j+2*g)%4==1:
        n=r.randrange(2)
        pick,left,right=r.choice(PICK)
        q=pick.replace("#",(left,right)[n]).replace("~",things[n]).replace("%",things[n^1])
        start.extend([(q,"~",p.WORD,role[0],()),(r.choice(WHO),"*","holder",role[0],()),
                      (r.choice(WHERE).replace("@",name),"+","place",role[0],())])
        name=r.choice(REF)
    first=r.choice(LEAD).replace("@",name)
    pattern0=r.choice(BOTH if task=="reversal"else ONLY)
    intro,do,end=r.choice(event.INTRO),r.choice(event.START),r.choice(event.END)
    one,two=r.choice(NEEDS[key][a]),r.choice(NEEDS[key][b])
    finish=(r.choice(LATER).replace("@",things[1]),"+","place",role[1],())
    reserve=r.choice(STOP)
    for side,k,on,off in [(0,a,one,two),(1,b,two,one)]:
        line=first+pattern0.replace("%",on).replace("#",off)
        if task=="withdraw"and side:
            turn=(first+pattern0.replace("%",one)+reserve,"",c.CANCEL,(),())
        else:
            if task=="unspecified"and side:line=r.choice(WRITE).replace("@",name)
            need,act,result=event.SCENES[key].lessons[k]
            story=" ".join((intro,"* had the ~.",need,do.replace("@",act),result,end))
            turn=(line,story,c.TALE,role[0],())
        yield (*start,turn,finish)


def batch(i,j):
    # Interleave paired stories with the same earlier rehearsal as PLAYHOUSE.
    assert i in (1,2,3)and 1<=j<=STEPS
    z=p.train(i,j,"mixed")
    return [*assignment(i,j,0),*assignment(i,j,1),*(z[2:4]if j%2 else z[4:6]),*z[6:]]


def training(i,j,lex,arm):
    assert arm in ARMS
    cases=batch(i,j)
    values=[lex.package(t)for t in cases]
    size=(max(len(z[0])for z in values)+31)//32*32
    assert 0<size<=384,(i,j,size)
    return cases,values,size


def audit(i,lex):
    import promptbook_cases as test
    assert set(NEEDS)==set(ITEMS)and all(len(t)==3 for t in NEEDS.values())
    assert len({s for t in NEEDS.values()for u in t for s in u})==108
    assert {s for t in NEEDS.values()for u in t for s in u}.isdisjoint(
        s for t in test.CUES.values()for u in t for s in u)
    held={v for a,roles,queries,z in test.deck()for v in [a,z,*[s for s,_ in queries]]}
    held.update(v for a,asks,role,chat in bc.deck()for v in [*a,*asks])
    for seed in (1,2,3):
        held.update(v for a,b,_,_,_ in c.exam(seed,"goal")for v in [*a,b[c.TALE]])
        held.update(row[1]for z in desk.plans(seed)for row in z["turns"])
    course=hashlib.sha256()
    codes=hashlib.sha256()
    coverage=Counter()
    freq=Counter()
    lesson=set()
    worlds=set()
    longest=0
    for j in range(1,STEPS+1):
        batch0,rows,size=training(i,j,lex,ARMS[0])
        assert len(batch0)==N
        for n in (0,2):
            a,b=batch0[n:n+2]
            assert a[:-2]==b[:-2]and a[-1]==b[-1]and a[-2][0]!=b[-2][0]and a[-2][1]!=b[-2][1]
            worlds.add(a[0][0])
            if n==2 and j%2:
                assert Counter(pattern.findall(a[-2][0]))==Counter(pattern.findall(b[-2][0]))
            for x in (a,b):
                assert len(x)<=SLOTS
                for turn in x:
                    assert 1<=len(pattern.findall(turn[0]))<=52,turn[0]
                    assert turn[0] not in held,turn[0]
                line,response,tag,roles,_=x[-2]
                lesson.add(line)
                if tag==c.TALE:
                    key=roles[0]
                    k,=[n for n,t in enumerate(event.SCENES[key].lessons)if all(v in response for v in t)]
                    coverage[key,k]+=1
                    longest=max(longest,len(lex.pieces(x[-2])[0]))
                else:assert tag==c.CANCEL
        course.update(pin(batch0).encode("ascii"))
        for n,(x,y,l,slot)in enumerate(rows):
            codes.update(pin([x,y,l,slot]).encode("ascii"))
            freq.update(live=len(x),ticks=size,pieces=sum(t>=0 for t in y),marked=sum(t>=2 for t in l))
    assert len(coverage)==36 and sum(coverage.values())==2400 and longest<=128
    print(i,"worlds",len(worlds),"requests",len(lesson),"longest",longest,
          "practice range",min(coverage.values()),max(coverage.values()),dict(freq),flush=True)
    print(course.hexdigest(),codes.hexdigest(),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in range(1,4):audit(i,Lexicon(Path(sys.argv[1]),i))
