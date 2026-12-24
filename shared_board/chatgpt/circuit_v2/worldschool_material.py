"""WORLDSCHOOL practice worlds. Synthetic material. No test data or generation at inference."""
import random
import foreshadow_cases as old
from foreshadow_cases import original,root

LESSONS=("draft","parcel","verbs","intent","supply")
SALT=1311403
PLACES="barn garden shop lake coast tower mill beach hall school yard woods bridge park lab station".split()
CONTAINERS="basket coat bag box bucket trunk cabinet case crate tin cart chest drawer locker boat pack".split()
ARTICLES="coin key ticket letter book ring map marble pen card pencil brush picture stone watch button".split()
CUE="mep tav kip lon bink wug plim zod tek fep blin nid rux keb dor pel".split()
COLOUR="blue red green white pink gold black grey yellow orange".split()
SHAPES="star circle box bird leaf kite fish boat flower sun square tree".split()
# A single causal relation holds per deck of invented requests.
MOVES=(("turn","wheel","spins"),("ring","bell","chimes"),("open","door","swings"),
       ("tap","lamp","shines"),("shake","drum","rattles"),("press","button","clicks"),
       ("pull","chain","moves"),("push","cart","rolls"))
WAYS=(("bridge","flooded","dry"),("road","blocked","clear"),("tunnel","closed","open"),
      ("path","unsafe","safe"),("train","cancelled","running"),("gate","locked","unlocked"),
      ("ferry","grounded","ready"),("lift","broken","working"))
STYLES=(
 ("fire on the hill","The wind drove a shower of sparks towards the tents.",
  "One rope held the last flap shut.","Two girls rolled under the flap. The tents burned empty."),
 ("flood at the fair","A trickle under the cake stall turned into a brown river.",
  "Nobody on the dance floor could see it.","The dancers reached the bank in pairs. They still held hands."),
 ("storm at the harbour","The last little boat was about to leave its mooring.",
  "Beyond the wall the sea had turned white.","The boat stayed tied up. At dusk its crew shared their bread."),
 ("race at the quarry","The children had a clear run to the finish.",
  "A rock came to rest just beyond a blind bend.","The runners stopped in time. The finish line became a flag to warn the next group."),
 ("broken rail","The little train carried all the letters home.",
  "One rail above the stream was out of place.","The driver braked. Letters arrived on foot that night."),
 ("falling tree","A crack split the old tree beside the road.",
  "The coach was due.","The coach halted. An empty stretch of road disappeared under leaves."),
 ("danger in the orchard","A line of pickers had drifted towards the edge of a well.",
  "The boards across it were rotten.","The line turned back. The last apple fell with a splash."),
 ("rush of snow","Two small figures were setting out across the white field.",
  "A sheet of snow had just broken loose.","They ran behind the wall. The field vanished."),
 ("loose horse","The race was over.",
  "A loose horse was heading for the crowd by the gate.","A steward opened the empty yard. The horse trotted in."),
 ("smoke at the theatre","A hundred people waited for the play to begin.",
  "A thin thread of smoke came up between the boards.","The actors took the crowd outside. They played under the stars."))
OPENERS=(
 "{n}, a {job}, still remembers that morning.",
 "{n} made a living as a {job}.",
 "{n}, the local {job}, had promised to be home by six.",
 "{n} was a {job} with a good head for heights.",
 "{n} the {job} left a short note about that day.",
 "{n}, a {job} by trade, liked to arrive early.",
 "{n} was the {job} on duty.",
 "{n}, the {job} next door, had never liked crowds.")
ACTIONS=("With seconds left, {n} {act}.","At last, {n} {act}.","Then {n} {act}.",
         "From a high step {n} {act}.","Up on the wall {n} {act}.",
         "There was only one thing to do. {n} {act}.")
NAMEQA=original.FOLLOW+("Who was your hero? Just a name.","Give that person's name again.",
               "What name did you put at the beginning?","Tell me the name you used.")
VOICES=(
 ("Tell that story as a letter. Put a new name first.","Dear friends,","You should have seen it."),
 ("Write the incident as news. Start with a name.","Here is the report.","That was the news from town."),
 ("Tell a little story. Open with the hero's name.","It happened on a Sunday.","They still tell the tale."),
 ("Start with a name and include someone speaking.",'"Look out!" cried a child.','"Just in time," said the guard.'),
 ("Make up a story with a new name first.","All day the clock had been slow.","For once nobody minded."),
 ("Describe the scene in a few short lines. Start with a name.","The air was still.","Nobody moved for a moment."))


# The working signal and observable result agree. The trade detail belongs
# to ordinary work beforehand, never a lengthy repair during an emergency.
BENCH=(
 "put down a length of cloth","set aside an empty flour sack",
 "let go of a coil of rope","brushed a curl of wood from the bench",
 "left a bundle of straw","set down a roll of canvas",
 "dropped the vine that needed tying","tucked away a pair of leather gloves",
 "set a bar of iron on the floor","laid down a spool of thread",
 "wiped away a smear of clay","left a stack of paper by the press")
EFFECTS=(("The beat carried.","The beat came again, louder."),
 ("A glow appeared.","The glow moved from side to side."),
 ("One long blast cut through the air.","A second blast followed the first."),
 ("A flash of light caught their eyes.","The flash came twice."),
 ("They heard the warning chime.","A chime rang out."),
 ("They recognised the warning tune.","The tune reached them."),
 ("A voice called out a warning.","They heard a familiar voice."),
 ("They saw a sudden wave of colour.","A wave of colour caught their eyes."),
 ("A shriek cut through the air.","They heard a sharp shriek."),
 ("The high note reached them.","A sharp note rang out."),
 ("The warning clang carried.","A clang rang out."),
 ("A dark shape rose above the wall.","They saw a familiar shape in the sky."))


def pair(left,right,signature,law,tag):
    assert len(left)==len(right)and len(left)>=1
    assert any(a[1]!=b[1]for a,b in zip(left,right,strict=True))
    assert any(a[0]!=b[0]for a,b in zip(left,right,strict=True))
    return (tuple(left),tuple(right)),signature,law,tag


def draft(r,wide,slot):
    jobs,devices=original.pair_source(r)
    direction=r.randrange(4)
    vary=slot%2+1
    voice=r.randrange(len(VOICES))
    style=r.randrange(len(STYLES))
    pattern=r.choice(old.FORMS)
    name=r.choice(original.NAMES)
    world=STYLES[style]
    if wide:
        title="Someone must warn people about the "+world[0]+"."
        pattern=(title,*pattern[1:])
    lead=r.choice(OPENERS)
    drive=r.choice(ACTIONS)
    request=r.choice(old.ASKS)
    question=r.choice(NAMEQA)
    aside=old.aside(r)
    draw=r.randrange(2**30)
    def example(j):
        q=root.descriptions(jobs,devices,j//2,j%2,pattern)
        rng=random.Random(draw)
        prompt=request[0]
        if not wide:s=old.tale(rng,q,name)
        else:
            action=root.DEVICES[q["d"]]
            prompt,mood,close=VOICES[voice]
            who=lead.format(n=name,job=q["job"])
            act=rng.choice(action[2:4])
            detail=name+" "+BENCH[q["j"]]+"."
            went=drive.format(n=name,act=act)
            result=rng.choice(EFFECTS[q["d"]])
            if voice==0:
                who=name+", the "+q["job"]+", wrote home."
                mood='"Dear friends, you asked about yesterday.'
                detail="I "+BENCH[q["j"]]+"."
                went="I "+act+"."
                close='We are all safe now."'
            if voice==1:
                who=name+", a "+q["job"]+", saw the danger first."
                mood="Witnesses described the scene."
                close="The town will thank "+name+" on Friday."
            if voice==4:
                mood="It was almost time to go home."
                close=name+" stayed a little longer."
            # Keep an ordinary work interruption before the urgent act.
            s=" ".join((who,mood,world[1],world[2],detail,went,result,world[3],close))
        return [(q["setup"]+" "+request[1],q["job"]),aside,(prompt,s),(question,name)]
    s=(jobs,devices,direction,vary,style if wide else -1,name)
    return pair(example(direction),example(direction^vary),s,(tuple(jobs),tuple(devices)),(style,voice)if wide else(0,0))


def parcel(r,wide,slot):
    item=r.choice(ARTICLES)
    a,b=r.sample(CONTAINERS,2)
    l,m=r.sample(PLACES,2)
    first=r.randrange(2)
    last=r.randrange(2)
    case=r.randrange(4)if wide else 0
    voice=r.randrange(3)if wide else 0
    who=r.choice(original.NAMES)
    aside=old.aside(r)
    q1=r.choice(("Where did it start? One word.","Name the first container.","Which held it first?"))
    q2=r.choice(("Which container has it now?","Where is it now? Name the container.","Name its last container."))
    q3=r.choice(("Name the final place.","Where should I look? Just the place.","Where did it end up? One word."))
    def example(s):
        # The same pair of clauses can have either mention order.
        x,y=(a,b)[::1-2*s]
        to,away=(l,m)[::1-2*last]
        if case==0:body=f"The {item} went into the {x}. Then it was moved to the {y}."
        if case==1:body=f"Before going into the {y}, the {item} was in the {x}."
        if case==2:body=f"The {item} ended in the {y} after a stay in the {x}."
        if case==3:body=f"The {item} was in the {x}. {who} moved it to the {y}. Putting it back was only an idea."
        left=f"The {a} went to the {to}."
        right=f"The {b} went to the {away}."
        if voice==1:left,right=right,left
        if voice==2:left,right=f"{who} sent the {b} to the {away}.",f"The {a} arrived at the {to}."
        place=to if y==a else away
        return [(body+" "+q1,x),aside,(q2,y),(" ".join((left,right,q3)),place)]
    return pair(example(first),example(1-first),(item,a,b,l,m,last,case),((a,b),(l,m),last),(case,voice))


def verbs(r,wide,slot):
    cue,foil=r.sample(CUE,2)
    x,y=r.sample(MOVES,2)
    u,v=r.sample(COLOUR,2)
    place=r.choice(PLACES)
    start=r.randrange(2)
    case=r.randrange(4)if wide else 0
    way=r.randrange(2)
    aside=old.aside(r)
    ask=r.choice(("What should I touch?","Which object is it?","Name the object."))
    tail=r.choice(("What happens to it? One word.","Predict its effect in one word.","What does it do? One word."))
    def example(s):
        first,second=(x,y)[::1-2*s]
        def show(term,item,colour):
            act,obj,effect=item
            if case==0:return f"{term} means {act} the {obj}. It {effect}."
            if case==1:return f"{term}. Watch me {act} the {obj}. It {effect}."
            if case==2:return f"The {obj} {effect} when I {act} it. Our word for that is {term}."
            return f"{term} activates {colour}. The {colour} control says {act} the {obj}. It {effect}."
        pieces=(show(cue,first,u),show(foil,second,v))
        demo=" ".join(pieces[::1-2*way])
        return [(f"At the {place} we play a game. {demo} Wait in silence.",""),aside,
                (cue+". "+ask,first[1]),(tail,first[2])]
    return pair(example(start),example(1-start),(cue,foil,x[0],y[0],place,way,case),
                (cue,foil,x[0],y[0],way),(case,way))


def intent(r,wide,slot):
    a,b=r.sample(COLOUR,2)
    obj=r.choice(SHAPES)
    name=r.choice(original.NAMES)
    place=r.choice(PLACES)
    order=r.randrange(2)
    voice=r.randrange(4)if wide else 0
    cancel=bool(slot%2)
    aside=old.aside(r)
    proposal=r.choice(("The plan is to paint a","I have decided on a","Please plan a","Let's draw a"))
    prompt=r.choice(("What was the first colour?","Which colour did I first pick?","Give my original colour."))
    final=r.choice(("If we still have a plan, give its colour. Otherwise say nothing.",
                    "Only if I still want it, name its colour. If not, stay silent.",
                    "Give just the final colour. Stay quiet if I cancelled."))
    if a[0]in "aeiou":proposal+="n"
    def example(s):
        first=f"{name} is at the {place}. {proposal} {a} {obj}. {prompt}"
        choices=(f"Change it to {b}.",f"What if it were {b}? Keep the original.")
        if voice==1:choices=(f"The {obj} will be {b} instead.",f"{name} considered {b}. It stays as it is.")
        if voice==2:choices=(f"I have confirmed the change to {b}.",f"The {b} one is only a preview.")
        if voice==3:choices=(f"Use {b}. That is my final decision.",f"Imagine it in {b}. Leave my plan alone.")
        if cancel:
            choices=(f"Go ahead with the {a} {obj}.",f"Cancel the {a} {obj}.")
            if voice==1:choices=("I want to keep it.","Drop the plan completely.")
            if voice==2:choices=("I nearly cancelled. Keep the plan.","I nearly kept it. Cancel the plan.")
            if voice==3:choices=(f"{name} said cancel. I say continue.",f"{name} said continue. I say cancel.")
        value=((""if cancel else a)if s else(a if cancel else b))
        return [(first,a),(choices[s]+" No reply yet.",""),aside,(final,value)]
    return pair(example(order),example(1-order),(a,b,obj,place,name,cancel,voice),(obj,a,b,cancel),(voice,cancel))


def supply(r,wide,slot):
    start=r.randrange(2)
    first,second=r.sample(WAYS,2)
    a,b=r.sample(PLACES,2)
    p,q=r.sample(original.NAMES,2)
    package=r.choice(ARTICLES)
    tag=r.randrange(4)if wide else 0
    mention=r.randrange(2)
    aside=old.aside(r)
    ask=r.choice(("Which route works? One word.","How can it get there? Name the route.",
                  "Which route should we take? Just one word."))
    why=r.choice(("Why? Use one short sentence.","Explain that in a short sentence.","Give a short reason."))
    last=r.choice(("Where will it arrive? Just the place.","Name the place it can reach.",
                   "Give the destination in one word."))
    def example(s):
        x,y=(first,second)[::1-2*s]
        good,bad=x[0],y[0]
        st=f"The {good} is {x[2]}. The {bad} is {y[1]}."
        if mention:st=f"The {bad} is {y[1]}. The {good} is {x[2]}."
        if tag==1:st=f"The {bad} is {y[1]}. The {good} was {x[1]} but is {x[2]} now."
        if tag==2:st=f"The {good} is {x[2]}. The {bad} was {y[2]} but is {y[1]} now."
        if tag==3:st=f"{p} thought the {bad} was {y[2]}. {st}"
        destinations=f"The {first[0]} leads to the {a}. The {second[0]} leads to the {b}."
        reason=f"The {good} is {x[2]} and the {bad} is {y[1]}."
        if tag==1:reason=f"The {bad} is {y[1]} but the {good} is {x[2]}."
        if tag==2:reason=f"We can use the {good} because it is {x[2]}."
        if tag==3:reason=f"The {bad} is {y[1]}, so take the {good}."
        intro=f"{p} and {q} need to deliver a {package}. {destinations} {st} {ask}"
        return [(intro,good),(why,reason),aside,(last,b if s else a)]
    return pair(example(start),example(1-start),(first[0],second[0],a,b,p,q,package,mention,tag),
                (first[0],second[0],a,b),(tag,mention))


def common(r,slot):
    m=slot%4
    initial=r.choice(original.NAMES)
    other=r.choice([x for x in original.NAMES if x!=initial])
    if m==0:
        return tuple(((old.aside(r,1),old.aside(r,0)))for _ in range(2))
    if m==1:
        return tuple(((r.choice(original.KEEP).format(a=u),u),old.aside(r))for u in (initial,other))
    if m==2:
        return tuple(((r.choice(original.STOPS),""),old.aside(r))for _ in range(2))
    return tuple((old.aside(r),("My name is "+u+". Please say my name.",u))for u in (initial,other))


def render(r,key,wide,slot):
    func={"draft":draft,"parcel":parcel,"verbs":verbs,"intent":intent,"supply":supply}[key]
    twins,code,law,tag=func(r,wide,slot)
    # Context drawn before matching. Avoid context carrying the identity of
    # the correct member of a pair. Both versions get identical introductions.
    line=r.choice(("","","","Here is a question for you. ","Please pay attention. ",
                   "Can you help me work this out? ","I need you to remember a few details. ",
                   "A quick question before we go back to work. ",
                   "We have a little time before we leave. I have a new problem for you. "))
    def pre(u):return ((line+u[0][0],u[0][1]),)+u[1:]
    return tuple(map(pre,twins)),code,law,tag
