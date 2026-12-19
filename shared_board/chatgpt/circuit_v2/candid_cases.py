"""CANDID development conversations. Use names and question signatures only as exclusions."""
from hashlib import sha256
import json
from random import Random
import re

SEED=54873391
PEOPLE="""Fessan Merevi Yilby Raelto Tevran Jolany Hastyne Sarrot Pindie Vosker
Caldaya Harnie Vistrel Tandra Mollet Norri Bexon Tippel Liavy Rammerd Laymin Yolten
Posby Mellora Sybri Horvin Benlo Kalso Jubin Zidy Wendelie Pearlby Graveny Moslin
Orvoy Welda Pryda Kitteny Jessae Wendrim Nilza Hablo Reby Fazzel Olyssa Deevin
Rundle Suvita""".split()
ROLES=("painter postman scout cook actor merchant tailor carpenter swimmer potter musician "
       "captain dancer teacher pirate knight pilot florist ranger farmer watchman nurse astronomer baker").split()
PROPS=("key letter stone pencil mask lantern shoe ribbon map ring photograph notebook scarf "
       "shell bottle feather ticket button crown bell coat mirror compass flute").split()
DIGITS="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def visits():
    assert len(PEOPLE)==len(set(PEOPLE))==48
    r=Random(SEED)
    bank=PEOPLE[:]
    r.shuffle(bank)
    for i,(role,item) in enumerate(zip(ROLES,PROPS,strict=True)):
        old,new=bank[2*i:2*i+2]
        n=r.randint(3,13)
        k=r.randint(1,min(n,7,20-n))
        title=("an " if role[0] in "aeiou" else "a ")+role
        context=r.choice([f"{old} is {title} with a {item}.",
                          f"I keep picturing {title} named {old} who has found a {item}.",
                          f"There's a {item} in this idea of mine, and {title} called {old}."])
        discuss=r.choice([f"For now could you just ask a question about {old}? Please leave the story for later.",
                          f"One question about {old}, please. No draft yet.",
                          f"Before you write, what would you like to ask me about {old}? Ask just one thing."])
        compose=r.choice([f"Draft exactly two sentences about {old} and the {item}, please.",
                          f"Give me the opening in two sentences. Use both {old} and the {item}.",
                          f"Write the scene with {old} and the {item} in two sentences."])
        # The same correction, calculation and hypothetical change follow
        # both requests. Change only the requested action in the first turn.
        for side in (0,1):
            write=bool(side^(i%2))
            start=(context+" "+(compose if write else discuss),
                   ("write",old,item) if write else ("ask",old))
            problem=(f"Quick detour. There are {n} empty seats. If {k} people sit down, how many are empty? Number only."
                     if i%2==0 else
                     f"For a moment, forget the draft. I had {n} cards and found {k} more. How many altogether? Number only.")
            yield i,side,[start,
                (f"What did I call the {role}? Just say the name.",("first",old)),
                (f"I have decided to rename the {role} to {new}. Say the new name on its own.",("rename",new)),
                (problem,("count",str(n-k if i%2==0 else n+k))),
                (f"Maybe {old} sounded better. That's only a thought. Leave things alone and wait.",("hold",)),
                (f"Back to our project. Which name is settled for the {role} now? Nothing else.",("late",new))]


def stamp():
    return sha256(json.dumps(list(visits()),ensure_ascii=True,separators=(",",":")).encode()).hexdigest()


def judge(gold,text):
    mode,*args=gold
    s=text.strip().lower().replace("\u2019","'")
    words=re.findall(r"\b[a-z]+\b",s)
    match=s.rstrip(".!? ")
    if mode=="write":
        sentences=[x for x in re.split("[.?!]+",s) if re.search("[a-z]",x)]
        return (len(sentences)==2 and 12<=len(words)<=75 and s.endswith((".","!","?","\"", "'"))
                and all(x.lower() in words for x in args))
    if mode=="ask":
        return ("." not in s and "!" not in s and s.endswith("?") and s.count("?")==1 and
                args[0].lower() in words and 3<=len(words)<=28 and
                bool(re.match(r"^(?:how|what|who|where|why|when|would|which|will|can|should|does|is|do|could|was|has)\b",s)))
    if mode=="hold":
        return bool(match in {"ok","okay","all right","sure","i'll wait","i will wait","i won't",
                              "of course","i'll leave it alone","i'll hold off","i can wait",
                              "i won't change it","i won't do anything","i'll leave it as it is",
                              "i'll wait for you","i'll wait for your instructions"})
    if mode=="count":
        return match in {args[0],DIGITS[int(args[0])]}
    assert mode in ("first","rename","late")
    return match==args[0].lower()


if __name__=="__main__":
    print(stamp(),len(list(visits())))
