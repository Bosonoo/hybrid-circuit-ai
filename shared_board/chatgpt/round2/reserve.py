"""Sealed, model-blind wording sets. Imported only by verification and scoring."""
import numpy as np


def held(s, group=0):
    if s < 5:
        n = ["dog", "cat", "sister", "best friend", "teacher"][s]
        if group == 0:
            return ([f"Which name did I give you for my {n}?",
                     f"What was my {n} called again?",
                     f"My {n} has a name. Can you recall it?",
                     f"Would you remind me of my {n}'s name please?"],
                    [f"I told you my {n} is called {{v}}.",
                     f"{{v}} is the name of my {n}.",
                     f"My {n}'s name is {{v}} by the way.",
                     f"Just remember that I call my {n} {{v}}."])
        return ([f"How about my {n}, what do I call them?",
                 f"Do you recall the name of my {n} at all?",
                 f"What did I say my {n}'s name was?",
                 f"Please name my {n} for me."],
                [f"My {n} is named {{v}}.",
                 f"The one I call {{v}} is my {n}.",
                 f"I have a {n} called {{v}}.",
                 f"Remember {{v}}, that is my {n}."])
    if s < 7:
        n = ["colour", "food"][s - 5]
        if group == 0:
            return ([f"Which {n} was my favourite again?",
                     f"Can you recall the {n} I like the most?",
                     f"Name the {n} that I prefer.",
                     f"What did I tell you was my favourite {n}?"],
                    [f"I would pick {{v}} as my favourite {n}.",
                     f"{{v}} is the {n} I prefer.",
                     f"The {n} I like most is {{v}}.",
                     f"Just remember that my favourite {n} is {{v}}."])
        return ([f"Of all the choices, which {n} did I pick?",
                 f"Which {n} comes first for me?",
                 f"Tell me what I said about my favourite {n}.",
                 f"What was that {n} I liked best?"],
                [f"{{v}} is my first choice of {n}.",
                 f"My favourite {n} would be {{v}}.",
                 f"I always pick {{v}} for {n}.",
                 f"The {n} that I love is {{v}}."])
    if group == 0:
        return (["Which town did I say I lived in?", "What was my home town again?",
                 "Can you recall where I live?", "Name the place I call home."],
                ["I told you I live in {v}.", "{v} is my home town.",
                 "The town where I live is {v}.", "I have my home in {v}."])
    return (["What place did I mention as my home?", "Please tell me the town where I live.",
             "Do you recall my home town?", "Where was it that I said I live?"],
            ["My home town is {v}.", "I am living in {v} now.",
             "You will find my home in {v}.", "I live in the town of {v}."])


def reword(people, seed, statements=False, group=0):
    # Build questions first so statements change without changing the questions.
    rng = np.random.default_rng(400833 + seed + group * 199)
    out = []
    for p in people:
        q = p["prompts"][:22] + [held(s, group)[0][rng.integers(4)] for s in p["audit"]]
        out.append(dict(p, prompts=q))
    if statements:
        for p in out:
            q = p["prompts"]
            for i in [0, 1, 2, 3, 4, 5, 7, 9]:
                values = p["first"] if i < 6 else p["final"]
                matches = [(int(s), v) for s, v in values.items()
                           if v in q[i].replace(",", " ").replace(".", " ").split()]
                if len(matches) != 1:
                    # A D3 value may be a word in another slot's statement.
                    from lessons import load_json, WORK, correct
                    d = load_json(WORK / "practice.json")
                    matches = [(int(s), v) for s, v in values.items()
                               if any(correct(t, j).format(v=v) == q[i]
                                      for t in d["slots"][int(s)]["tell"] for j in range(3))]
                assert len(matches) == 1
                s, v = matches[0]
                text = held(s, group)[1][rng.integers(4)].format(v=v)
                if i in (7, 9):
                    text = "Correction. " + text
                q[i] = text
    return out
