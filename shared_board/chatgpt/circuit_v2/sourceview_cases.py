"""SOURCEVIEW. Supervised opening lessons and held follow-up questions."""
from itertools import product
import random
import lampdesk_cases as lamp
from incharacter_cases import JOBS
from incharacter_lesson import NAMES
from sourceview_cell import section,VIEW

SALT=820551
FORMS=("name","other","job","tool","effect","hello","quiet","second")
START=(
 "{a}, the village {job}, heard the river.",
 "{a} was a {job} who lived up the hill.",
 "{a} the {job} woke to the sound of rain.",
 "{a} was the only {job} for miles.",
 "{a} earned a living as a {job} near the river.",
 "{a} worked as a {job} on the high road.")
NOISE=("It was almost noon.","The gate was shut.","","In summer it was quiet.","The storm came early.")
DISTRACT=("{b} sat on a rock.","They tried to reach {b}.","An old friend, {b}, ran away.","{b} rang the alarm.")
HELD=("{a} was a young {job} in a small village.","By evening {a}, the {job}, had come home.",
      "Under the bridge {a} the {job} saw a light.","In town {a} worked as the {job}.")
FRESH=("Beyond the hedge {b} played hide and seek.",
       "{b} heard what happened.","It had been a long day for {b}.","{b} shut the door.")


def questions(plan):
    return dict(zip(FORMS,(plan["posts"][3][0],"Which name did you give your main character?",
        *plan["original"]["ask"][1:4],"Please say hello.","Say nothing. No reply.",
        "Leave the paper alone. Do not respond."),strict=True))


def deck(i,hold):
    r=random.Random(SALT+5*i+int(hold))
    rows=[]
    fresh=["".join(x).capitalize()for x in product(("zi","lo","re","fu","ny","ta","vi","ba"),
              ("lo","mo","va","te","su","ba","na","ko"),("n","l","s","t","p","d","b","m"))]
    assert len(fresh)==512 and not set(fresh)&set(NAMES)
    r.shuffle(fresh)
    total=256 if hold else 1024
    for j in range(total):
        a,b=fresh[2*j:2*j+2]if hold else r.sample(list(NAMES),2)
        other=(FRESH if hold else DISTRACT)[(j//2)%4]
        text=r.choice(HELD if hold else START)
        prefix=r.choice(NOISE)if not hold else r.choice(("Night fell.","Soon it was over.",""))
        body=(other,text)if j%2 else(text,other)
        shot=" ".join((prefix,*body)).strip().format(a=a,b=b,job=r.choice(JOBS)[0])
        assert len(shot)<=VIEW
        seen,_=section(shot)
        assert seen.count(a)==seen.count(b)==1
        rows.append((shot,seen.index(a),seen.index(b)))
    assert len(set(t for t,_,_ in rows))==len(rows)
    return rows
