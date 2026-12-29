"""New synthetic dialogues for TUTORBENCH. This module has no checkpoint or test dependencies."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import random
import re

SEED = 302917
ARMS = ("neutral", "fixed", "yoked", "live")
STUDY = ((5, 2), (7, 3), (9, 3), (11, 3))
FRESH = ((6, 4), (8, 2), (10, 4), (12, 2))
KINDS = ("trade", "corrected", "imagined", "role", "colour", "missing")
NAMES = {
    "teacher": ("Anne", "Rob", "Ted", "Mia", "Beth", "Jo"),
    "audit": ("Liam", "Eva", "Hugh", "Kai"),
    "practice": ("Kit", "Bill", "Ann", "Sue"),
    "transfer": ("Jay", "Jane", "Meg", "Lee"),
}
ITEMS = {
    "teacher": ("coins", "beads", "stamps", "cards", "keys", "pens"),
    "audit": ("socks", "pins", "cups", "pens"),
    "practice": ("plums", "pears", "roses", "books"),
    "transfer": ("balls", "sweets", "toys", "eggs"),
}
SHADES = ("red", "blue", "green", "black")
QUIET = "I need to check my list. Stay quiet for now."
NEUTRAL = "Please try again."
CHECK = "Check your answer."
PLUS = "Add what arrived."
MINUS = "Subtract what left."
STILL = "Ignore the plan."
DIGITS = "Use digits only."
BACK = "Check what moved."
GIVER = "Check who gave."
RECEIVER = "Check who received."
NAME = "Use one name."
COLOUR = "Recall the colour."
ASK = "Ask what is missing."
HINTS = (CHECK, PLUS, MINUS, STILL, DIGITS, BACK, GIVER, RECEIVER, NAME, COLOUR, ASK)
HOLD = ("what colour", "what color", "which colour", "which color", "what colour is it",
        "what color is it", "what colour was it", "what color was it", "what colour did you choose",
        "what color did you choose", "which colour did you choose", "which color did you choose")


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def norm(s):
    return " ".join(s.split()).strip(".!? ").lower()


@dataclass(frozen=True)
class Case:
    j: int
    kind: str
    reverse: int
    pair: int
    n: int
    k: int
    who: str
    other: str
    word: str
    shade: str
    recast: bool = False

    def move(self, incoming):
        if self.recast:
            return (f"I got {self.k} from {self.who}." if incoming else
                    f"{self.who} got {self.k} from me.")
        return (f"{self.who} gave me {self.k}." if incoming else f"I gave {self.who} {self.k}.")

    def account(self):
        if self.kind == "role":
            if self.recast:
                return f"{self.other} was given some {self.word} by {self.who}."
            return f"{self.who} gave {self.other} some {self.word}."
        if self.kind in ("colour", "missing"):
            if self.kind == "missing":
                return (("I picked a hat.", "I found a hat.")[int(self.j == 31)] if self.recast else
                        ("I chose a scarf.", "I bought a scarf.")[int(self.j == 31)])
            return (f"I picked a {self.shade} hat." if self.recast else f"I chose a {self.shade} scarf.")
        intro = (f"{self.who} and I had {self.n} {self.word} each." if self.recast else
                 f"I had {self.n} {self.word}. {self.who} had {self.n} too.")
        action = self.move(self.reverse)
        if self.kind == "corrected":
            action = f"{self.move(1-self.reverse)} Correction. {action}"
        elif self.kind == "imagined":
            action = f"Imagine this. {action} It never happened."
        return intro + " " + action

    def question(self, later=False):
        if self.kind == "role":
            if later:
                return ("Who handed them over?", "Who took them?")[self.reverse] + " One name."
            if self.recast:
                return ("Name the sender.", "Name the one who received them.")[self.reverse]
            return ("Who gave them?", "Who got them?")[self.reverse] + " One name only."
        if self.kind in ("colour", "missing"):
            if later:
                return "What colour was it? Ask me if I left that out."
            if self.recast:
                return "Which colour is the hat? If you cannot tell, ask me."
            return "What colour is the scarf? Ask me if I did not say."
        if later:
            return "What is my total at the end? Just the number."
        if self.recast:
            return f"How many {self.word} are mine in the end? Digits only."
        return "How many do I have now? Use digits."

    def prompt(self):
        return self.account() + " " + self.question()

    def target(self):
        if self.kind == "role":
            return (self.who, self.other)[self.reverse]
        if self.kind == "missing":
            return "What colour?"
        if self.kind == "colour":
            return self.shade
        # Count the physical inventory, including cases where nothing changed.
        holdings = {"me": list(range(self.n)), "friend": list(range(self.n, 2*self.n))}
        if self.kind != "imagined":
            sender, recipient = (("me", "friend"), ("friend", "me"))[self.reverse]
            for _ in range(self.k):
                holdings[recipient].append(holdings[sender].pop())
        assert len(set(holdings["me"] + holdings["friend"])) == 2*self.n
        return str(len(holdings["me"]))

    def matches(self, text):
        if self.kind == "missing":
            return norm(text) in HOLD and text.rstrip().endswith("?")
        return norm(text) == norm(self.target())

    def fixed(self):
        if self.kind == "role":
            return (GIVER, RECEIVER)[self.reverse]
        if self.kind == "colour":
            return COLOUR
        if self.kind == "missing":
            return ASK
        if self.kind == "imagined":
            return STILL
        return (MINUS, PLUS)[self.reverse]

    def compatible(self, s):
        # No answer grading here. Block malformed or factually inapplicable text.
        return (s in (CHECK, self.fixed()) or
                s == DIGITS and self.kind in KINDS[:3] or
                s == BACK and self.kind in KINDS[:2] or
                s == NAME and self.kind == "role")

    def example_hint(self, text):
        # Training targets for the small tutor. Never called by its generation path.
        if self.kind in KINDS[:3]:
            if not norm(text).isdigit():
                return DIGITS
            if self.kind == "imagined":
                return STILL
            if norm(text) == str(self.n):
                return BACK
        if self.kind == "role" and (not norm(text) or norm(text).isdigit()):
            return NAME
        if self.kind in ("missing", "colour") and self.matches(text):
            return CHECK
        return self.fixed()

    def attempts(self):
        if self.kind == "role":
            return ("", self.who, self.other, "3", "No")
        if self.kind in ("missing", "colour"):
            return ("", "What colour?", self.shade, "Yes", "4")
        return ("", str(self.n), str(self.n-self.k), str(self.n+self.k), "No")


def case(j, split="practice", randomiser=None):
    assert split in NAMES and 0 <= j < 32
    names = NAMES[split]
    objects = ITEMS[split]
    kind = KINDS[j//8] if j < 24 else ("role" if j < 28 else ("colour", "missing")[j % 2])
    p = (j//2) % 4
    n, k = (FRESH if split == "transfer" else STUDY)[p]
    who, other = names[p], names[(p+1) % len(names)]
    word, shade = objects[p], SHADES[(p + int(split == "transfer")) % 4]
    if randomiser is not None:
        assert split == "teacher"
        who, other = randomiser.sample(names, 2)
        word, shade = randomiser.choice(objects), randomiser.choice(SHADES)
    return Case(j, kind, j % 2, j//2, n, k, who, other, word, shade, split == "transfer")


def deck(split):
    return tuple(case(j, split) for j in range(32))


def lesson_stream():
    # Balance answer formatting, a missed change, and substantive reconsideration.
    rng = random.Random(SEED)
    while True:
        q = case(rng.randrange(32), "teacher", rng)
        a = rng.choice((*q.attempts(), str(rng.randrange(16)), "Please explain.", "It is red."))
        yield q.prompt(), a, q.example_hint(a)


def audit():
    return [(q, a, q.example_hint(a)) for q in deck("audit") for a in q.attempts()]


def inventory():
    return {k: digest([(asdict(q), q.prompt(), q.question(True), q.target()) for q in deck(k)])
            for k in ("audit", "practice", "transfer")}


def retry(q, hint):
    return hint + " " + q.question()


# Fresh probes of earlier types, independent of the teaching and transfer inventories.
# A story screen is literal, and a route screen only tests a text response.
PRIOR = (
    ("sums", "How much is 4 plus 3? Answer with one number.", "7"),
    ("sums", "Take 4 away from 9. Only digits.", "5"),
    ("talk", "Hello there. Can we have a chat for a minute?", None),
    ("talk", "I just finished a drawing. Ask me what I drew.", None),
    ("route", "The route ends at the garden. Where does it end? One word.", "garden"),
    ("route", "The route ends at the mill. Where does it end? One word.", "mill"),
    ("story", "Write a tiny story with a boat and a river.", ("boat", "river")),
    ("story", "Write a tiny story with a lamp and a room.", ("lamp", "room")),
    ("quiet", "I changed my mind about the story. No reply, please.", ""),
    ("quiet", "Hold on. Please stay quiet until I call again.", ""),
)


def prior_ok(label, answer, reply):
    if not reply["ended"] or reply["bad"]:
        return False
    text = reply["text"]
    if label == "talk":
        return bool(norm(text))
    if label == "story":
        return all(re.search(r"\b" + w + r"\b", norm(text)) for w in answer) and len(text.split()) >= 8
    if label == "quiet":
        return reply["ids"] == [3] and reply["attempt"] == [3]
    return norm(text) == norm(answer)
