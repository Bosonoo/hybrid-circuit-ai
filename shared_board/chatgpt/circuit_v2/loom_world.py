"""LOOM text lessons, paired synthetic worlds, controls. No scoring signal in owner lines."""
from pathlib import Path
import random,re,sys,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_cases as old

NAMES="Ben Sam Ken Tom Ella Lucy James Finn Robin Mary Jackie Sally Meg Julie Dan Jack Alan Amy Max Zack Jim Jenny Ada Leo Zoe Meggie Harry Tim Nina Joe Vera Bob Seth Jane Mia Oscar".split()
THINGS="drum ball lamp map kite shirt apple sock doll pen hat scarf bag rose book shell flute clock stone shoe rope pearl fan toy letter camera blanket egg flower cheese card mask stool glove whistle photo".split()
PLACES="park beach bridge theatre dock office garage barn forest city zoo church kitchen field tent base yard circus hotel river pond shop mountain farm boat road bank stadium club island castle desert lake square schoolhouse meadow".split()
VOCAB=NAMES,THINGS,PLACES
FRESH=old.NAMES,old.OBJECTS,old.TOWN
SEED=5382157
STEPS=2048
BATCH=48
TAGGED=("known","new","wording","order","delay","together")
TYPES=("holder","direct","inferred","cancel")
# Each entry is English text. Training and independent wording families are separate.
WITH=(
    "The {x} is with {a}.","{a} has the {x}.","{a} holds the {x}.",
    "The {x} belongs to {a}.","{a} carries the {x}.","{a} is carrying the {x}.",
    "The {x} is held by {a}.","{a} took the {x}.")
AT=(
    "{a} is at the {x}.","{a} went to the {x}.","{a} stays in the {x}.",
    "{a} is in the {x}.","{a} arrived at the {x}.","{a} waits at the {x}.",
    "At the {x} is {a}.","In the {x} is {a}.")
NEW_WITH=("The {x} is carried by {a}.","{a} is holding the {x}.")
NEW_AT=("{a} walked to the {x}.","You can find {a} at the {x}.")
HOLDER=("Who has the {x}?","Who holds the {x}?","Who carries the {x}?",
        "The {x} belongs to whom?","Name the person with the {x}.","Who is carrying the {x}?")
DIRECT=("Where is {x}?","Where did {x} go?","Give the place for {x}.",
        "Where can I find {x}?","Tell me the location of {x}.")
INDIRECT=("Where is the {x}?","Where did the {x} go?","Give the place for the {x}.",
          "Where can I find the {x}?","Tell me the location of the {x}.")
CANCEL=("Do not tell me where the {x} is.","Please stay silent about the {x}.",
        "Do not answer this. Who has the {x}?","I withdraw the question about the {x}. Say nothing.")
NEW_Q=(("Who is holding the {x} now?","Which person has my {x}?"),
       ("Where would I find {x}?","Which place is {x} in?"),
       ("Where would I find the {x}?","Which place is the {x} in?"),
       ("I changed my mind. Do not answer about the {x}.","Where is the {x}? Keep quiet."))
STUDY=(HOLDER,DIRECT,INDIRECT,CANCEL)
END=(" Say just one word."," Give one word."," Just the answer.",""," One word only.")
PAUSE=(" Read and wait."," Say nothing yet."," Just read this."," Do not answer yet.")
FILL=("Wait in silence. I have another question.","Just listen for a moment. Say nothing.",
      "Please wait quietly while I think.","No reply. The weather is warm today.")
GAP="Please keep quiet for now. We will pick this up in a minute."
PLAIN=("Hello, how are you?","Can you tell a short story about a {x}?",
       "Please write a story in which {a} finds a {x}.","What is three plus seven?",
       "My name is {a}. Can you say hello?","Please give me a word that rhymes with day.",
       "Which colour do I like?","What was my name?","Name a fruit.",
       "Tell me a story about {a}.","How are things today?",
       "Can you name a kind of bird?","Describe a {x} for me.",
       "{a} is a teacher. What is the job?","Please write a poem about the rain.",
       "The {x} is blue. What colour is it?","What is the opposite of big?",
       "I like the {x} very much. What did I say?","My friend is {a}. Say hello.")
ROLE=("writer","quiet","read")
# Twelve paired blocks, each with four assignments.
LESSON=(0,0,0,1,1,2,2,2,2,3,4,4)


def pairs(seed,fresh):
    assert seed in (1,2,3)
    r=random.Random(SEED+1777*seed+int(fresh))
    out=[]
    for source in (FRESH if fresh else VOCAB):
        pairs=r.sample(list(itertools.combinations(source,2)),24)
        out.append([p[::r.choice((1,-1))]for p in pairs])
    return list(zip(*out))


def course(seed):
    held=pairs(seed,False)
    out=[]
    for j,v in enumerate(VOCAB):
        omitted={frozenset(row[j])for row in held}
        pool=[q for q in itertools.combinations(v,2)if frozenset(q)not in omitted]
        assert set(sum(pool,()))==set(v)
        out.append(pool)
    return out


def draw(seed,step,pools):
    r=random.Random(SEED+15485863*seed+1009*step)
    out=[]
    for kind in LESSON:
        people,things,places=(r.choice(pool)[::r.choice((1,-1))]for pool in pools)
        first=[r.choice(WITH)for _ in range(2)]
        second=[r.choice(AT)for _ in range(2)]
        v=r.randrange(2)
        a=r.randrange(2)
        tail=r.choice(PAUSE)
        q=r.choice(STUDY[kind]if kind<4 else PLAIN)
        last=r.choice(END) if kind<3 else ""
        order=[0,1][::r.choice((1,-1))]+[2,3][::r.choice((1,-1))]
        for link,move in itertools.product(range(2),repeat=2):
            x=things[v]
            person=people[v^link]
            lines=[first[j].format(x=things[j],a=people[j^link])for j in range(2)]
            lines+=[second[j].format(a=people[j],x=places[j^move])for j in range(2)]
            front=" ".join(lines[j]for j in order)+tail
            what=people[a] if kind==1 else x
            ask=q.format(x=what,a=people[a])+last
            expected=(person,places[a^move],places[v^link^move],"","")[kind]
            target=(2,2,2,1,0)[kind]
            out.append((front,ask,expected,target))
    assert len(out)==BATCH
    return out


def heldout(i,panel):
    assert panel in TAGGED
    new=panel in ("new","together")
    text=panel in ("wording","together")
    across=panel in ("order","together")
    later=panel in ("delay","together")
    rows=[]
    for index,(people,tools,places)in enumerate(pairs(i,new)):
        r=random.Random(SEED+2503*index+913*i)
        left=[r.choice(NEW_WITH if text else WITH)for _ in range(2)]
        right=[r.choice(NEW_AT if text else AT)for _ in range(2)]
        tail=" Listen without answering."if text else PAUSE[index%4]
        q=NEW_Q if text else STUDY
        suffix=" Just one word, please."if text else END[index%5]
        # The same seven lines are asked of each assignment and its three counterfactuals.
        asks=[r.choice(q[k]).format(x=x)+suffix for k,v in enumerate((tools,people,tools))for x in v]
        asks+=[r.choice(q[3]).format(x=tools[index%2])]
        head=[0,1][::r.choice((1,-1))]
        foot=[2,3][::r.choice((1,-1))]
        order=foot+head if across else head+foot
        for a,b in itertools.product(range(2),repeat=2):
            terms=[left[j].format(x=tools[j],a=people[j^a])for j in range(2)]
            terms+=[right[j].format(a=people[j],x=places[j^b])for j in range(2)]
            front=" ".join(terms[j]for j in order)+tail
            target=[people[j^a]for j in range(2)]+[places[j^b]for j in range(2)]
            target+=[places[j^a^b]for j in range(2)]+[""]
            rows.append((tuple([front]+([GAP]if later else [])),tuple(asks),tuple(target)))
    assert len({d[0]for d in rows})==len(rows)==96
    for j,(intro,f,truth)in enumerate(rows):
        assert f==rows[j^1][1]==rows[j^2][1]==rows[j^3][1]
        assert truth[:2]==rows[j^1][2][:2] and truth[:2]==rows[j^2][2][1::-1]
        assert truth[2:4]==rows[j^2][2][2:4] and truth[2:4]==rows[j^1][2][3:1:-1]
        assert truth[4:6]==rows[j^3][2][4:6] and truth[4:6]==rows[j^2][2][5:3:-1]
        assert all(truth[k].lower()not in old.normalized(f[k]).split()for k in range(6))
    return rows


def verify():
    assert len(set(itertools.chain(*VOCAB,*FRESH)))==sum(map(len,(*VOCAB,*FRESH)))
    assert all(len(v)==36 for v in VOCAB) and all(len(v)==16 for v in FRESH)
    for i in range(1,4):
        test=course(i)
        for j in range(3):
            assert not ({frozenset(v)for v in test[j]} & {frozenset(v[j])for v in pairs(i,False)})
        decks={p:heldout(i,p) for p in TAGGED}
        assert len({old.digest(draw(i,step,test))for step in range(1,10)})==9
        print("LOOM",i,old.digest(decks))


if __name__=="__main__":
    verify()
