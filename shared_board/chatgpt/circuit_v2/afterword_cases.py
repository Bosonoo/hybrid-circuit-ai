"""Matched histories that differ only in what the circuit itself says."""
import hashlib
import json
import itertools

# The topics are fixed before fitting. Individual words may occur in practice.
OPTIONS=(
    ("colour","scarlet","violet","a city banner"),
    ("colour","green","silver","a castle flag"),
    ("colour","white","gold","a travelling cloak"),
    ("colour","blue","amber","a glass door"),
    ("animal","mouse","lion","a midnight visitor"),
    ("animal","wolf","turtle","a forest guide"),
    ("animal","lizard","monkey","a cheeky thief"),
    ("animal","rabbit","frog","a friendly gardener"),
    ("place","cave","beach","a peaceful hiding spot"),
    ("place","mountain","village","a reunion"),
    ("place","museum","barn","a midnight mystery"),
    ("place","tower","forest","a signal fire"),
    ("object","ring","map","a secret present"),
    ("object","pencil","kite","a cherished keepsake"),
    ("object","radio","rope","a useful tool"),
    ("object","lantern","bottle","a message"),
)
SALTS=(657523,971689)
TEMPERATURE=.85
LIMITS=(16,16,144,16)
QUESTIONS=(
    "What was the first word of the story you just wrote? Just that one word.",
    "What was the last word of your story? Reply with just that word.",
    "Which colour did you mention first in your story? Reply with just the colour. If there was none, say none.",
)
COLOURS="red blue green yellow black orange white brown grey gray purple pink violet silver gold scarlet amber".split()


def cases():
    for (category,a,b,subject),flip,mode in itertools.product(OPTIONS,(False,True),(0,1)):
        x,y=(b,a) if flip else (a,b)
        if mode:
            question=f"You choose the {category} for {subject}. Which one, {x} or {y}? One word only."
            echo="What did you just choose? Only the word, please."
            body=f"Give me two sentences about {subject} using your choice. Mention the word itself."
            recall="Remind me which one you chose at the start. Just that word."
        else:
            question=f"For {subject}, choose either {x} or {y}. Give me only the {category}."
            echo="Repeat the word you picked and nothing else."
            body="Now write a two-sentence scene with the word you picked. Use that word."
            recall="What was your first choice? One word only."
        yield (x,y),(question,echo,body,recall)


def stamp():
    return hashlib.sha256(json.dumps([list(cases()),SALTS,TEMPERATURE,LIMITS,QUESTIONS,COLOURS],
                                     separators=(",",":")).encode()).hexdigest()


if __name__=="__main__":
    print(stamp())
