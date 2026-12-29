"""WORKSHEET. Paired English and maths histories. No trained components, clocks or files."""
from pathlib import Path
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import openhouse_cases as voice
from openhouse_cases import N,SLOTS,STEPS,pin,put

# The loss tag is removed before the first numerical observation. Even a teacher
# example contains just what one participant could say to the other.
EN,NUM,USE,OLD=("read","sum","apply","anchor")
DOMAINS=(EN,NUM,USE,OLD)
PEOPLE=tuple(voice.NAMES)
THINGS="apples shells stones coins pears beads buttons candles marbles books stamps cards roses pencils pens blocks kites pins cups keys oranges socks plums tickets".split()
SMALL="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
# Order-independent reserves include eight and three. No primary operation in the
# training generator may use either orientation, even inside the second step.
HOLD=((8,3),(6,2),(9,4),(7,5),(10,3),(11,6),(12,5),(13,8),(14,4),(15,7),(16,9),(17,6))
SEEN=((8,4),(6,3),(9,2),(7,4),(10,5),(11,2),(12,3),(13,4),(14,7),(15,6),(16,5),(17,8))
TEST=set(HOLD)
LEVELS=("familiar","pairs","phrases","both","range","long","imagined","repaired")
PRACTICE=tuple((n,k)for n in range(4,19)for k in range(2,min(n,10))if (n,k) not in TEST)
assert set(SEEN)<=set(PRACTICE)and len(set(HOLD))==len(set(SEEN))==12
COUNTING=("Only give the number.","Use digits.","Answer in digits.","Just the number please.")
WHO=("Only the name.","Give just the name.","Answer with a name.","One name please.")
STOP=("Keep this in mind. No reply.","Please don't answer until I ask.",
      "Wait for the question. Say nothing.","Stay quiet for now.","Don't reply to this part.",
      "Don't respond yet.","Hold off on a reply.","Just listen without answering.")
MATH=(
 ("How much is % plus ~?","How much is % minus ~?"),
 ("Add ~ to %.","Subtract ~ from %."),
 ("Find the sum of % and ~.","Find the difference between % and ~."),
 ("Increase % by ~.","Decrease % by ~."),
 ("I start at % and gain ~. What do I have?","I start at % and lose ~. What do I have?"),
 ("Count ~ more than %.","Count ~ fewer than %."),
 ("Start with %. Add ~. What is the result?","Start with %. Take away ~. What is the result?"),
 ("Work out % + ~.","Work out % - ~."))
FORMS=(
 ("{a} gave {k} {x} to {b}.","{b} received {k} {x} from {a}."),
 ("{a} handed {b} {k} {x}.","{b} got {k} {x} from {a}."),
 ("{a} sent {k} {x} to {b}.","{b} was sent {k} {x} by {a}."),
 ("{a} passed {k} {x} over to {b}.","{b} took {k} {x} from {a}."))
ROLES=(
 ("Who gave some away?","Who received them?"),
 ("Who had fewer at the end?","Who finished with more?"),
 ("Whose supply went down?","Whose supply went up?"),
 ("Who gave the {x}?","Who got the extra {x}?"),
 ("Which person gave something to the other?","Which person was given something?"))
FACTS=("At first {a} and {b} had {n} {x} each.","Both {a} and {b} started with {n} {x} each.",
       "{a} had {n} {x}. {b} had {n} as well.","{a} and {b} each owned {n} {x}.")
ASK=("How many {x} does {name} have now?","What is the new total for {name}?",
     "How many are left with {name}?","How many does {name} hold at the end?")
IMAGINE=("They thought about the exchange but it never happened.","That was a plan. They left things as they were.",
         "That was only a suggestion. Nobody handed anything over.")
RETURN=("After that, {b} gave one back to {a}.","Then {a} got one back from {b}.",
        "Next, {b} returned one to {a}.")
REWRITE=("I was wrong. They actually did the opposite.","Correction. It went the other way.",
         "I mixed up their names. Here is what really happened.")
DIRECT=("Who had the larger share?","Who received the extra ones?","Who ended up with more?")
VERBS=(("followed","was followed by"),("helped","was helped by"),("called","was called by"),
       ("thanked","was thanked by"),("invited","was invited by"),("taught","was taught by"),
       ("visited","was visited by"),("found","was found by"),
       ("greeted","was greeted by"),("heard","was heard by"),("surprised","was surprised by"))
LEX=(
 ("brave","willing to face danger","afraid"),("silent","making no sound","noisy"),
 ("swift","moving fast","slow"),("gentle","kind and careful","rough"),
 ("scarce","hard to find","plentiful"),("tiny","very small","huge"),
 ("damp","slightly wet","dry"),("wooden","made of wood","metal"),
 ("bright","giving a lot of light","dim"),("brief","lasting a short time","long"),
 ("cheerful","feeling happy","sad"),("calm","feeling peaceful","angry"),
 ("fragile","easy to break","strong"),("empty","holding nothing","full"),
 ("neat","tidy and clean","messy"),("quiet","making little noise","loud"))
CAUSE=(
 ("the plants were dry","watered them","they looked fresh again"),
 ("the room was dark","turned on a light","the room became bright"),
 ("the floor was wet","wiped it with a towel","the floor became dry"),
 ("the dog was hungry","filled its bowl with food","the dog ate"),
 ("the parcel was too heavy","asked for help","two people carried it together"),
 ("the door was locked","used a key","the door opened"),
 ("the air was cold","put on a coat","the cold felt less sharp"),
 ("the cup was empty","filled it with water","the cup was full"),
 ("the path was muddy","put on boots","the mud stayed off the socks"),
 ("the room was stuffy","opened a window","fresh air came in"),
 ("a friend was lost","showed the way","the friend found the right road"),
 ("the music was too loud","turned it down","it was easier to speak"),
 ("the paint was still wet","waited for it to dry","the paint did not smear"),
 ("the string was too long","cut it with scissors","it was shorter"),
 ("the hill was steep","took a rest","the climb became easier"),
 ("the sun was too bright","put on a hat","the hat shaded the face"))


def calc(n,k,give):
    return n-k if give else n+k


def expression(n,k,give,style,suffix,word=False):
    x,y=(SMALL[n],SMALL[k]) if word else (str(n),str(k))
    return MATH[style][int(give)].replace("%",x).replace("~",y)+" "+suffix


def scene(a,b,n,k,x,style,rev,voice,order=False,word=False):
    options=dict(a=a,b=b,x=x,n=SMALL[n]if word else n,k=SMALL[k]if word else k)
    # Cross the first name, direction of transfer and passive voice independently.
    intro=FACTS[style].format(**dict(options,a=b if order else a,b=a if order else b))
    move=FORMS[rev][voice].format(**options)
    return intro,move


def sentences(r,a,b):
    verb,inverse=r.choice(VERBS)
    first,second=r.sample([a,b],2)
    quantity=r.choice(WHO)
    direction=r.randrange(2)
    lhs,rhs=(first,second)if not direction else (second,first)
    return f"{lhs} {(verb,inverse)[direction]} {rhs}.",f"Who {verb} the other person? "+quantity,first


def sums(r,n,k,a,b,x):
    u,v=r.choice([pair for pair in PRACTICE if pair[0]!=n and pair[1]!=k and
            all(calc(*pair,t)!=calc(n,k,t)for t in (0,1))])
    phrase=r.randrange(len(MATH))
    suffix=r.choice(COUNTING)
    query=r.randrange(4)
    form=r.randrange(2)
    word=r.random()<.15
    stem=r.choice(("There are","We counted","Here are"))
    ask=r.choice(("How many now?","What is the total now?","What number do I end with?"))
    example,question,ans=sentences(r,a,b)
    more=r.choice(("gained","collected","found","got"))
    less=r.choice(("lost","gave away","dropped","used"))
    quiet=r.choice(STOP)
    def one(give):
        value=calc(n,k,give)
        symbolic=put(expression(n,k,give,phrase,suffix,word),str(value),NUM)
        if query<2:
            basic=f"I had {u} {x} and {less if give else more} {v}. {ask} {suffix}"
        else:
            fn="took away"if give else "added"
            basic=f"{stem} {u} {x}. {a} {fn} {v}. {ask} {suffix}"
        field=put(basic,str(calc(u,v,give)),USE)
        read=put(example+" "+question,ans,EN)
        # A second problem with independent answers, never the same signed result.
        compare=put(f"Which is {'smaller'if form else 'larger'}, {n} or {k}? {suffix}",str(k if form else n),NUM)
        return field,read,compare,put(quiet,"",OLD),symbolic
    return [one(False),one(True)]


def transfers(r,n,k,a,b,x):
    initial=r.randrange(4)
    style=r.randrange(4)
    voice=r.randrange(2)
    word=r.random()<.12
    suffix=r.choice(COUNTING)
    target=r.choice((a,b))
    other=b if target==a else a
    setup=r.choice(STOP)
    actor=r.randrange(2)
    post=r.choice(ROLES)[actor].format(x=x)+" "+r.choice(WHO)
    ask=r.choice(ASK).format(name=target,x=x)+" "+suffix
    second=r.choice(ASK).format(name=other,x=x)+" "+suffix
    card=r.choice(("ordinary","ordinary","ordinary","ordinary","imagined","return","real","correct"))
    if card=="return"and (n,k-1)in TEST:card="ordinary"
    back=r.choice(RETURN)
    dismiss=r.choice(IMAGINE)
    repair=r.choice(REWRITE)
    detail=r.choice(("How many were there for each person at first?","How many did each person start with?"))
    later=r.choice(("How many moved in that exchange?","How many changed hands?"))
    after=r.choice(("Describe what actually happened in one sentence.","Say what happened in a short sentence."))
    def one(reverse):
        giver,recipient=(b,a)if reverse else(a,b)
        intro,move=scene(giver,recipient,n,k,x,initial,style,voice,reverse,word)
        if card=="correct":
            wrong=FORMS[style][1-voice].format(a=recipient,b=giver,k=k,x=x)
            move=wrong+" "+repair+" "+move
        if card=="imagined":move="Consider this idea. "+move+" "+dismiss
        if card=="return":move+=" "+back.format(a=giver,b=recipient)
        amount=k-int(card=="return") if card!="imagined"else 0
        desc=f"{giver} gave {k} {x} to {recipient}."
        if card=="return":desc+=f" {recipient} gave one back."
        if card=="imagined":desc=f"No exchange took place. Each still had {n} {x}."
        role=put(post,(giver,recipient)[actor],EN)
        if card=="imagined":role=put("Did anyone actually give anything away? Answer yes or no.","No",EN)
        if card=="real":role=put("Did the exchange really take place? Answer yes or no.","Yes",EN)
        line=put(intro+" "+move+" "+setup,"",OLD)
        first=put(ask,str(calc(n,amount,target==giver)),USE)
        nextq=put(second,str(calc(n,amount,other==giver)),USE)
        partial=put((detail if card in ("return","imagined")else later)+" "+suffix,str(n if card in ("return","imagined")else k),NUM)
        final=put(after,desc,USE)
        return line,role,first,partial,nextq,final
    return [one(False),one(True)]


def reading(r,n,k,a,b,x):
    w,meaning,rival=r.choice(LEX)
    choose=r.randrange(2)
    name=r.choice(WHO)
    reason,action,result=r.choice(CAUSE)
    line,question,first=sentences(r,a,b)
    label=r.choice(("Who acted first?","Who did it earlier?","Which person went first?"))
    later=r.choice(("Who did it later?","Who went second?","Who was last?"))
    order=r.choice(("arrived","spoke","left","ran","sat down","stood up","sang","called"))
    review=r.choice(("Why did","For what reason did"))
    by=r.choice(("because","since"))
    word=r.choice(("means","can mean"))
    question1=f"Which word {word} {meaning}?"
    terminator=r.choice(("Give me one word.","One word only.","Just the word."))
    pronoun=r.choice(("Who did this?","Who took that action?"))
    def one(reverse):
        left,right=(b,a)if reverse else(a,b)
        real=f"{left} {action} {by} {reason}. Then {result}."
        use=put(real+" "+pronoun+" "+name,left,EN)
        why=put(f"{review} {left} do that?","Because "+reason+".",EN)
        sequence=f"{a} {order} {'after'if reverse else 'before'} {b}."
        then=put(sequence+" "+(label,later)[choose]+" "+name,(left,right)[choose],EN)
        swap=(w,rival)if reverse else(rival,w)
        meaningq=put(f"{question1} Choose between {swap[0]} and {swap[1]}. {terminator}",w,EN)
        ref=put(line+" "+question,first,EN)
        stamp=put(f"Think back to who {order} first. "+name,left,EN)
        return use,why,then,meaningq,ref,stamp
    return [one(False),one(True)]


def pick(i,j):
    r=random.Random(775163+i*81727+j*7103)
    schedule=[]
    for group in (sums,transfers,reading):
        n,k=r.choice(PRACTICE)
        a,b=r.sample(PEOPLE,2)
        x=r.choice(THINGS)
        pair=group(r,n,k,a,b,x)
        r.shuffle(pair)
        schedule.append((n,k,pair))
    return schedule


def contacts(i,j):
    assert 1<=i<=3 and 1<=j<=STEPS
    out=[t for _,_,pair in pick(i,j)for t in pair]
    # One complete social or advice thread plus one original story/permission history.
    prior=voice.contacts(i,j)
    # Keep the earlier hours game out. Its clock pairs have their own split.
    for row in (prior[(j-1)%4],prior[6+((j-1)//4)%2]):
        out.append(tuple((q,a,OLD,role,meta)for q,a,_,role,meta in row))
    return out
