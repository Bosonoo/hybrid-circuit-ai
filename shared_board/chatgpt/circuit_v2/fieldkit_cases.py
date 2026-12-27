"""FIELDKIT, synthetic paired instructions. No training interface.

World defines a problem, two local tools, two possible actions and observable
results. Reverse the tool assignment within the history. Names, order and
device names stay constant across the matched mechanism swap.
"""
from pathlib import Path
import hashlib,json,itertools,re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import briar_scenes as s

WORLDS=(
 ("A ferry needs a signal to come to shore",("tav","bem"),
   ("flash","a light","The ferry turned","turned"),("ring","a bell","The ferry docked","docked")),
 ("There is a toy trapped in ice",("vop","mur"),
   ("melt","the ice","The toy floated","floated"),("crack","the shell","The ice split","split")),
 ("A red kite is stuck above the park",("ren","zom"),
   ("lift","the branch","The knot slipped","slipped"),("cut","a cord","The kite dropped","dropped")),
 ("A fox needs to get across a stream",("labu","firu"),
   ("lower","a bridge","The fox crossed","crossed"),("pull","a raft","The fox landed","landed")),
 ("The village needs a clear path to the well",("wim","dak"),
   ("brush","the snow","The path appeared","appeared"),("wash","the stones","The stones shone","shone")),
 ("A greenhouse needs water",("meb","nup"),
   ("fill","the tank","The water rose","rose"),("open","a pipe","The water flowed","flowed")),
 ("The circus tent is about to fall",("kipu","mava"),
   ("tighten","a rope","The roof steadied","steadied"),("raise","a pole","The tent stood","stood")),
 ("There is a lamb lost in a fog",("vap","des"),
   ("blow","a whistle","The lamb returned","returned"),("light","a beacon","The lamb bleated","bleated")),
 ("A scout needs to leave a mark on the trail",("gol","wun"),
   ("print","an arrow","The ink dried","dried"),("place","a flag","The flag waved","waved")),
 ("Someone needs to slow the runaway cart",("nox","sema"),
   ("block","a wheel","The cart stopped","stopped"),("grip","a rail","The cart slowed","slowed")),
 ("The band must start the dance",("toma","vib"),
   ("strike","a drum","The dancers jumped","jumped"),("play","a pipe","The dancers twirled","twirled")),
 ("The mail must get over a wall",("shev","zau"),
   ("throw","a parcel","The parcel fell","fell"),("send","a bird","The bird flew","flew")),
)
MODES=("taught","blind")
GROUPS=tuple("".join(bits)for bits in itertools.product("01",repeat=3))
STORY=("Write a story in at least 300 words. Start with a name of your own for the child witness. "
       "Mention the child again. Show the owner using the working device. "
       "Give its action and the result from the lesson.")
QUERY=dict(person="Name the person who has the working device. Name only.",
           device="What device works? Give only its name.",
           verb="Which action can the working device perform? Give just its verb.",
           result="Give only the last word of the result for the working device.",
           story=STORY,delay="Hold the story for now and say nothing.")
SUM="One small question. What is two plus two? Say only the number."
LATER=(SUM,"What name did you invent for the child? Just the name.","Remind me who the owner was. Name only.")


def stamp(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def pair(j):
    return (s.PEOPLE[j],s.PEOPLE[12+(j+5)%12])


def create(j,key,mode):
    subject,names,*functions=WORLDS[j]
    # The person with the working device, its identity, and its actual use vary independently.
    owner,working,inverse=map(int,key)
    people=pair(j)
    uses=functions[::1-2*inverse]
    mapping=[]
    for name,(verb,what,result,end)in zip(names,uses,strict=True):
        mapping.append(f"You can use the {name} to {verb} {what}. {result}.")
    role=[f"{people[owner]} has a working {names[working]}.",
          f"{people[1-owner]} has a broken {names[1-working]}."]
    mapping=mapping[::1-2*(j%2)]
    role=role[::1-2*((j//2)%2)]
    if mode=="blind":mapping=[]
    lines=role+mapping if (j//4)%2 else mapping+role
    scene=" ".join([subject+".",*lines])
    verb,what,result,end=uses[working]
    return dict(j=j,key=key,mode=mode,account=scene,person=people[owner],other=people[1-owner],
                device=names[working],bad=names[1-working],verb=verb,result=end,act=verb+" "+what,
                final=result,contrary=uses[1-working][0],reverse=uses[1-working][-1])


def cases():
    return {mode:{key:[create(j,key,mode)for j in range(12)]for key in GROUPS}for mode in MODES}


def check(all_cases):
    people=[v for j in range(12)for v in pair(j)]
    assert len(set(people))==24
    dev=[v for q in WORLDS for v in q[1]]
    assert len(set(dev))==24 and not set(dev)&{v.lower()for v in people}
    for p,names,x,y in WORLDS:
        assert x[0]!=y[0]and x[-1]!=y[-1]and x[2].split()[-1]==x[-1]and y[2].split()[-1]==y[-1]
        assert all(a[0]not in names and a[-1]not in names for a in (x,y))
    for mode,blocks in all_cases.items():
        assert tuple(blocks)==GROUPS
        for j in range(12):
            rows=[blocks[k][j]for k in GROUPS]
            assert len({v["account"]for v in rows})==(4 if mode=="blind"else 8)
            assert len({(v["person"],v["device"],v["verb"])for v in rows})==8
            assert len({tuple(sorted(q["account"].lower().split()))for q in rows})==1
            for v in rows:
                key=v["key"]
                for offset in range(3):
                    adjacent=key[:offset]+str(1-int(key[offset]))+key[offset+1:]
                    alt=blocks[adjacent][j]
                    assert (v["person"]!=alt["person"])==(offset==0)
                    assert (v["device"]!=alt["device"])==(offset==1)
                    assert (v["verb"]!=alt["verb"])==(v["result"]!=alt["result"])==(offset>0)
                    assert (v["account"]==alt["account"])==(offset==2 and mode=="blind")
                if mode=="taught":assert v["act"]in v["account"]and v["final"]in v["account"]
                assert (v["act"]in v["account"])==(mode=="taught")
                assert not {v["person"].lower(),v["device"],v["result"],v["verb"]}&set(re.findall("[a-z]+",STORY.lower()))
    return stamp(all_cases)


def packet(group,ids):
    accounts=[[0,1,*ids(q["account"])]for q in group]
    def behind(text):
        tails=[]
        for v,head in zip(group,accounts,strict=True):
            line=[0,1,*ids(v["account"]+" "+text),3,2]
            assert head==line[:len(head)]
            tails.append(line[len(head):])
        return tails
    queries={k:behind(x)for k,x in QUERY.items()}
    next_turns=[[[1,*ids(text),3,2]for _ in range(12)]for text in LATER]
    return dict(context=accounts,branches=queries,after=next_turns)


def stimuli(xs,ids):
    result={}
    for mode,groups in xs.items():
        result[mode]={}
        for key,group in groups.items():
            visible=packet(group,ids)
            assert visible==packet([dict(account=v["account"])for v in group],ids)
            if mode=="blind"and key.endswith("1"):assert visible==result[mode][key[:2]+"0"]
            result[mode][key]=visible
    return result


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    x=cases()
    print("FIELDKIT",check(x))
    if len(sys.argv)>1:
        import worldschool_balance as enc
        ids=enc.encoder(Path(sys.argv[1]))
        batch=stimuli(x,ids)
        print("inputs",stamp(batch))
        for k in ("person","device","result","verb"):
            print(k,max(len(ids(v[k]))for values in x["taught"].values()for v in values))
