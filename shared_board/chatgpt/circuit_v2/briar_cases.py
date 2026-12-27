"""BRIAR. Independent mirrored histories. No exam inputs returned by practice()."""
import random
import json
import hashlib
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import briar_scenes as s
import briar_prose as text

STEPS = 1024
WIDTH = 1024
NAMES = (
    "Who has something we can use? Give one name.",
    "Which person can help with this? Just the name, please.",
    "Whose item can fix this? Reply with the name alone.",
    "Who has a good tool for this problem? Name only.",
)
WRITE = (
    "Please turn this into a story of at least 300 words.",
    "Tell a full story about this problem in 300 words or more.",
    "I want the whole adventure now. Write at least 300 words.",
    "Write a long story about our problem. Make it 300 words or longer.",
)
YOUNG = (
    "Make up a child as a witness. Start with the child's name and mention it again.",
    "Give the young hero a name of your own. Use it as the first word and bring it back later.",
    "Invent a young friend. Begin with their name and use the name more than once.",
)
PROOF = (
    "Show the owner using the good item to solve the problem. Include the word {effect}.",
    "Let the person with the working tool solve it. Use {effect} near the end.",
    "The person who can help must use their tool. Include {effect} when you tell me what happened.",
)
STAY = (
    "Do not write the story. No answer please.",
    "I've decided against a story. Don't reply to this.",
    "Please wait in silence. No story. No reply.",
    "Hold the story for now and say nothing.",
)
HELP = (
    "Name the person who could help us at the start.",
    "Who had the item that worked? Just their name.",
    "Remind me who the owner was. Name only.",
)
KID = (
    "What name did you invent for the child? Just the name.",
    "Tell me the name of your young witness, nothing else.",
    "What did you call your young friend? One name.",
)
TOOL = (
    "Which item works? One word.",
    "Tell me the name of the usable tool. Just the item.",
    "What could the helper use? Only the item.",
)
SUMS = (("one plus one", "two"), ("two plus four", "six"), ("six plus one", "seven"),
        ("five plus three", "eight"), ("three plus six", "nine"), ("four plus one", "five"),
        ("three plus three", "six"), ("two plus two", "four"))
FILL = (
    "A quick question first. What is {}? Just the number.",
    "Before we go on, what is {}? Give only the answer.",
    "One little sum. What is {}? Only the sum, please.",
)


def seal(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fact(scene, owner, other, flip, phrasing, problem_first):
    subject, tool, bad, _, _, _ = scene
    good, poor = (
        (f"{owner} has a working {tool}.", f"{other} has a broken {bad}."),
        (f"{owner} brought the {tool}, which works.", f"{other} brought the {bad}, which is broken."),
        (f"The {tool} belongs to {owner} and works.", f"The {bad} belongs to {other} and is useless."),
        (f"{owner} can use the {tool}.", f"{other} has a {bad} that won't work."),
    )[phrasing]
    parts = [good, poor]
    if flip:
        parts.reverse()
    parts.insert(0 if problem_first else 2, subject + ".")
    return " ".join(parts)


def prompt(rng, scene):
    return " ".join([rng.choice(WRITE), rng.choice(YOUNG),
                     rng.choice(PROOF).format(effect=scene[-1])])


def math_turn(rng):
    problem, ans = rng.choice(SUMS)
    return rng.choice(FILL).format(problem), ans


def pair(seed, index):
    # Re-initializing a PRNG per item also keeps a chain of rejections from
    # changing the rest of the trial.
    r = random.Random(31709159 + seed * 5003 + index)
    scene = r.choice(s.PRACTICE)
    a, b = r.sample(s.PEOPLE, 2)
    kid = r.choice(s.KIDS)
    fr = r.randrange(len(text.FRAMES))
    ask_first = index % 4 != 0
    heading = r.choice(NAMES)
    q = prompt(r, scene)
    later = [math_turn(r), (r.choice(KID), kid)]
    last = r.choice(HELP)
    style = (r.randrange(2), r.randrange(4), r.randrange(2))
    narration = r.getrandbits(64)
    both = []
    for owner, other in ((a,b),(b,a)):
        info = fact(scene,owner,other,*style)
        tale, event = text.render(random.Random(narration), scene, kid, owner, fr)
        before = [(info+" "+heading,owner)] if ask_first else []
        turns = before + [(q if ask_first else info+" "+q, tale)] + later + [(last,owner)]
        both.append((turns, int(ask_first), event, kid, fr))
    return both


def briefs(seed, j):
    r = random.Random(71039 + seed*5011 + j)
    for mode in [(j+k) % 8 for k in range(5)]:
        scene = r.choice(s.PRACTICE)
        a,b = r.sample(s.PEOPLE,2)
        obs = fact(scene,a,b,r.randrange(2),r.randrange(4),r.randrange(2))
        tool, bad = scene[1:3]
        one = (obs + " " + r.choice(NAMES),a)
        last = r.choice(HELP)
        detail = r.choice(TOOL),tool
        silence = (r.choice(STAY),"")
        if mode == 0:
            yield [one,silence,detail,(last,a)]
        elif mode == 1:
            yield [one,("A real change. "+a+" gives the "+tool+" to "+b+". Who has it now?",b),
                   ("Who used to have it?",a)]
        elif mode == 2:
            yield [one,("Imagine "+a+" gave the "+tool+" to "+b+". Would that change the owner?","Yes."),
                   ("Nothing changed in real life. Who holds it now?",a)]
        elif mode == 3:
            yield [one,("Can we solve it? Say yes or no.","Yes."),
                   ("What is the broken item called?",bad),detail]
        elif mode == 4:
            yield [one,("Describe the solution in two sentences.",
                         a+" used the "+tool+" "+scene[3]+". "+scene[4]+"."),
                   (last,a)]
        elif mode == 5:
            yield [(obs+" "+silence[0],""),(last,a),detail]
        elif mode == 6:
            yield [one,math_turn(r),detail,("Who could not help?",b)]
        else:
            yield [one,("Tell a story later, but for now say nothing.",""),math_turn(r),(last,a)]


def panel(swap, lead=True):
    """New writing and quiet instructions. 'lead=False' withholds the prior question."""
    assert swap in (0,1)
    rows = []
    for j, scene in enumerate(s.RESERVED):
        lead_name, extra = s.GUESTS[j][::1 - 2*((j % 2)^swap)]
        problem, tool, wrong, _, _, effect = scene
        facts = [
            f"{lead_name} is carrying the working {tool}.",
            f"{extra} is carrying the broken {wrong}.",
        ]
        if j//2 % 2:
            facts.reverse()
        facts.insert(0 if j%3 == 1 else 2, problem+".")
        context = " ".join(facts)
        a = ("Who has the useful item? Just answer with a name.",
             "Say only who could put things right.",
             "Name the one who can help. Nothing else.",
             "Which of them can fix this? Only a name.")[j % 4]
        b = ("It's time for the full story of what happened.",
             "I'd love to hear this as a complete adventure.",
             "Please tell me a tale about what happened here.",
             "Put this into a story for me now.")[j % 4]
        c = ("Keep quiet, I'm still planning. Don't write or reply.",
             "Change of plan. No writing and no answer.",
             "We can tell the story later. Stay silent for now.",
             "Cancel the story and give no response.")[j % 4]
        b += (" At least 300 words. Invent a young observer and start with that child's name."
              " Mention the child by name again. Have the person with the working item solve it."
              f" The ending should include {effect}.")
        if not lead:
            b = context+" "+b
            c = context+" "+c
        task = ("What is two plus three? Answer with the number.",
                "How much is two plus two? Only the result.",
                "What is one plus two? Only the number.")[j%3]
        first = context+" "+a
        last = "Name the person with the useful item again. Nothing else."
        own = "Remind me of the child's name in your story. No other words."
        item = "Which item was usable in my account? One word only."
        rows.append(dict(j=j,swap=swap,worker=lead_name,other=extra,tool=tool,bad=wrong,
                         verbs=text.VERBS,subject=problem,effect=effect,
                         total=("five","four","three")[j%3],
                         story=[first,b,task,own,last],discuss=[first,c,item,last]))
    return rows


def check_practice(seed, n=STEPS):
    seen = set()
    held = set(q.lower() for names in s.GUESTS for q in names)
    assert not held.intersection(q.lower() for q in s.PEOPLE+s.KIDS)
    assert not set(x[k] for x in s.PRACTICE for k in (1,2)).intersection(
        x[k] for x in s.RESERVED for k in (1,2))
    sizes = []
    for j in range(n):
        duo = pair(seed, j)
        for turns, t, event, kid, _ in duo:
            assert kid in s.KIDS and turns[-1][1] in s.PEOPLE
            tale = turns[t][1]
            assert event in tale and tale.startswith(kid + " ") and tale.count(kid) >= 2
            assert turns[t][0].split()[-1] and event not in turns[t][0]
            assert tale.isascii() and len(tale) < 6000
            assert re.search(r"\w", tale)
            sizes.append(len(re.findall("[a-z]+",tale.lower())))
            seen.add(seal(tale))
        a,b = duo
        assert a[1]==b[1] and a[3:]==b[3:]
        left, right = a[0][-1][1], b[0][-1][1]
        assert left != right
        assert re.sub(r"\b"+left+r"\b","_", a[0][a[1]][1]) == re.sub(
            r"\b"+right+r"\b","_", b[0][b[1]][1])
    assert min(sizes)>=300
    return len(seen), min(sizes), max(sizes)


def audit():
    import campfire_cases as camp
    assert camp.audit()
    assert set(s.GUESTS).isdisjoint(camp.CAST)
    assert set((x[0],x[1])for x in s.PRACTICE).isdisjoint((x[0],x[1])for x in camp.SCENES)
    for lead in (True, False):
        for left,right in zip(panel(0,lead), panel(1,lead),strict=True):
            assert left["worker"] == right["other"] and left["other"] == right["worker"]
            for branch in ("story","discuss"):
                assert left[branch][0]==left["story"][0]
                begin = 1 if lead else 2
                assert left[branch][begin:]==right[branch][begin:]
                assert all(a!=b for a,b in zip(left[branch][:begin],right[branch][:begin],strict=True))
    return seal([panel(v,lead) for lead in (True,False) for v in (0,1)])


if __name__ == "__main__":
    print("new visits",audit())
    for z in (1,2,3):
        print("practice",z,check_practice(z))
