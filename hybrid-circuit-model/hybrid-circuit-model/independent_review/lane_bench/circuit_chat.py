"""Type to a trained circuit (15 December 2026). Written by Claude (an AI assistant made by Anthropic).

This opens one of the trained networks of circuit_lang3.py to circuit_lang7.py (or of CL1's circuit_lang.py, as the
first version of this script did) and lets a person type to it. A line
typed is read by the circuit one character a beat, as "Q: <the line>" and a new line; its reply is its own first
choice of character, beat after beat, until it ends the line itself.

The circuit's charges are part of it. They are saved after every turn beside the network, and the next chat
carries on from them: what it was told yesterday is still on its cells today, unless a new session was started
(the text it learned from says that nothing told in one session holds in the next) or it was put back to rest.

What it knows is small. It has only ever read talk_world.py's sentences: a dog's name, a favourite colour, a ball
under one of three cups, who is in which room, how many apples, a light and its switch, and a few greetings.
Inside that world a reply is either right or wrong, and this script says which (talk_world.reread works the right
reply out from the lines typed, with no network). Outside it there is no right reply and the circuit will say
something shaped like its world.

usage (from lane_bench/):
  python -I -B -u circuit_chat.py                          arm C, seed 1 of CL3, carrying on from its saved charges
  python -I -B -u circuit_chat.py --arm CH --seed 2
  python -I -B -u circuit_chat.py --test cl4 --arm C       a network of circuit_lang4.py (the long stretch)
  python -I -B -u circuit_chat.py --test cl5 --arm CA      a network of circuit_lang5.py (arms CA, CT, CM)
  python -I -B -u circuit_chat.py --test cl6 --arm CF      a network of circuit_lang6.py: links that remember (CF, CFH)
  python -I -B -u circuit_chat.py --test cl7 --arm CFB     a network of circuit_lang7.py: links that loop (CFB, CFL, CFR)
  python -I -B -u circuit_chat.py --test cl1 --arm L2      a network of CL1 (arms TL, TH, GRU, L2)
  python -I -B -u circuit_chat.py --net path/to/file.pt    the network's file, if it is not where its test saved it
  python -I -B -u circuit_chat.py --rest                   start from rest and forget the saved charges
  python -I -B -u circuit_chat.py say "Hello." "My dog's name is Rex." "What is my dog's name?"
                                                           the same without a keyboard: the lines, then the replies
  python -I -B -u circuit_chat.py sheet                    what it was taught to understand
  python -I -B -u circuit_chat.py check                    selftest (small networks, made here, on the processor)
While chatting: /new starts a new session, /rest puts every cell back to rest, /sheet, /help, /quit.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_lang as cl  # noqa: E402
import circuit_lang3 as c3  # noqa: E402
import circuit_lang5 as c5  # noqa: E402
import circuit_lang6 as c6  # noqa: E402
import circuit_lang7 as c7  # noqa: E402
import talk_world as tw  # noqa: E402

MAX_REPLY = 80
RESULTS = {"cl1": cl.OUT, "cl3": c3.OUT, "cl4": HERE / "results" / "circuit_lang4", "cl5": c5.OUT, "cl6": c6.OUT,
           "cl7": c7.OUT}
ARMS = {"cl1": cl.ARMS, "cl3": c3.ARMS, "cl4": c3.ARMS, "cl5": c5.ARMS, "cl6": c6.ARMS, "cl7": c7.ARMS}
KIND = {"C": "the cascade", "CH": "the cascade with memory cells", "CK": "the cascade with a looped layer",
        "CKH": "the cascade with a looped layer and memory cells", "GRU": "the GRU (not a circuit: the yardstick)",
        "L2": "the cascade as CL1 practised it", "TL": "the cups-game loop at language size",
        "TH": "the cups-game loop with hold switches", "CA": "the cascade with lookup cells",
        "CT": "the cascade with a transformer clump", "CM": "the cascade with a plain clump",
        "CF": "the cascade with links that remember", "CFH": "the cascade with memory cells and links that remember",
        "CFL": "the cascade with links that remember and loop", "CFR": "the cascade with links that remember and a reset line",
        "CFB": "the cascade with links that remember and loop, and a reset line"}
SHEET = f"""WHAT THIS CIRCUIT WAS TAUGHT (talk_world.py). End every line with its full stop or question mark, and write
numbers as words: it has no digits. Capital letters matter.

  Greetings    Hello.   Hi.   How are you?   Thank you.   Good morning.   Good night.
  Facts        My dog's name is Rex.   My cat is called Bella.      (dog, cat, sister, brother, friend, teacher)
               I have a dog.     ...it asks the name; answer with the name alone:   Rex.
               My favourite colour is blue.   I like blue best.
               My favourite food is pizza.    I love pizza.
               I live in Tamworth.            My home is in Tamworth.
    change     No, my dog's name is Max.      Actually, I live in Dubbo.
    ask        What is my dog's name?   What is my dog called?   What is my favourite colour?
               Which colour do I like best?   What is my favourite food?   Which food do I love?
               Where do I live?   Where is my home?
  Cups         I put the ball under the left cup.   The ball is under the middle cup.      (left, middle, right)
    change     I swap the left cup and the right cup.   I switch the middle cup and the right cup.
    ask        Where is the ball?   Which cup is the ball under?
  Rooms        Sam is in the kitchen.
    change     Sam goes to the garden.   Sam walks to the shed.
    ask        Where is Sam?
  Counting     I have three apples.                                                         (no, one ... ten)
    change     I get two more apples.   I lose one apple.   I give away two apples.         (one or two at a time)
    ask        How many apples do I have?
  The light    The light is on.   The light is off.
    change     I press the switch.   I flip the switch.
    ask        Is the light on?   Is the light off?
A question about something it has not been told should get: I don't know.

  names     {' '.join(tw.NAMES)}
  colours   {' '.join(tw.COLOURS)}
  foods     {' '.join(tw.FOODS)}
  towns     {' '.join(tw.TOWNS)}
  rooms     {' '.join(tw.ROOMS)}
  things    {' '.join(p for _, p in tw.THINGS)}
"""
HELP = """  /new     start a new session: the circuit was taught that nothing told before an empty line still holds
  /rest    put every cell back to rest (the state it had before it had read anything)
  /sheet   what it was taught to understand
  /quit    leave; its charges are already saved, and the next chat carries on from them"""


def net_file(test, name, seed):
    return c3.NETS / (f"{name}_s{seed}.pt" if test == "cl1" else f"{test}_{name}_s{seed}.pt")


def chat_file(test, name, seed):
    return c3.NETS / f"chat_{test}_{name}_s{seed}.pt"


def load(test, name, seed, dev="cpu", target=None, path=None):
    """The arm as its practice left it. For CL3's, CL4's, CL5's and CL6's arms every number the start-up set is in
    the saved file, so none is measured again here; CL1's arms are built as circuit_lang.load builds them."""
    if test == "cl1":
        X = tw.readers(seed, cl.B, cl.CAL_T + 1)
        arm = cl.Arm(name, seed, dev, target=target or cl.TARGET,
                     cal=torch.from_numpy(X[:cl.CAL_B, :cl.CAL_T].astype(np.int64)))
    elif test in ("cl6", "cl7"):
        arm = c7.Arm(name, seed, dev, target=target)         # the arms with links that remember (CL6's two, CL7's three)
    else:
        arm = c5.Arm(name, seed, dev, target=target)         # circuit_lang3's arms, and circuit_lang5's three
    arm.net.load_state_dict(torch.load(path or net_file(test, name, seed), map_location=dev))
    arm.net.eval()
    return arm


def strange(line):
    """The characters of a line that the circuit has no signal for."""
    return sorted({c for c in line if c not in tw.CHARS or c == "\n"})


class Chat:
    """One reader's running state, the turns of the session it is in, and the file both are kept in."""

    def __init__(self, arm, path=None, rest=False):
        self.arm, self.path = arm, path
        self.st, self.turns, self.read, self.saved = arm.start(1), [], 0, None
        if path is not None and path.exists() and not rest:
            got = torch.load(path, map_location=arm.dev)
            self.st, self.turns, self.read, self.saved = got["st"], got["turns"], got["read"], got["when"]

    def _run(self, ids):
        was, cl.FAST["on"] = cl.FAST["on"], False
        try:
            with torch.no_grad():
                lg, self.st = self.arm.run(torch.tensor([ids], dtype=torch.int64, device=self.arm.dev), self.st)
        finally:
            cl.FAST["on"] = was
        self.read += len(ids)
        return lg[0, -1]

    def say(self, line):
        """Type one line; returns the circuit's reply, and the right reply (None if the line is outside its world)."""
        nxt = int(self._run(tw.encode(f"Q: {line}\nA: ").tolist()).argmax())
        reply = []
        while nxt != 0 and len(reply) < MAX_REPLY:           # symbol 0 is the new line: the circuit ends its reply
            reply.append(nxt)
            nxt = int(self._run([nxt]).argmax())
        self._run([0])
        reply = tw.decode(reply)
        self.turns.append((line, reply))
        try:
            want = tw.reread("".join(f"Q: {q}\nA: {a}\n" for q, a in self.turns))[-1][1]
        except (KeyError, ValueError, IndexError):           # a change to something never told, a number it lacks
            want = None
        self.save()
        return reply, want

    def new(self):
        """The empty line that ends a session."""
        self._run([0])
        self.turns = []
        self.save()

    def rest(self):
        self.st, self.turns = self.arm.start(1), []
        self.save()

    def save(self):
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.saved = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
            torch.save(dict(st=self.st, turns=self.turns, read=self.read, when=self.saved), self.path)


def verdict(reply, want):
    if want is None:
        return "(a line from outside its world: there is no right reply to hold it to)"
    return "[right]" if reply == want else f"[wrong: the right reply is  {want}]"


def tested(test, name, seed):
    p = RESULTS[test] / f"{name}_s{seed}.json"
    if not p.exists():
        return ""
    r = json.loads(p.read_text())
    if "fresh" not in r:
        return ""
    return (f"In its test it got {r['fresh']['told']}% of questions about things it had been told right, every character "
            f"of the reply its first choice ({r.get('numbers', 0):,} trained numbers).")


def talk(test, name, seed, rest, lines=None, path=None):
    arm = load(test, name, seed, path=path)
    chat = Chat(arm, chat_file(test, name, seed), rest=rest)
    print(f"{test.upper()} arm {name}, seed {seed}: {KIND[name]}. {tested(test, name, seed)}")
    if chat.saved and not rest:
        print(f"Carrying on from the charges saved at {chat.saved}: {chat.read:,} characters read so far, "
              f"{len(chat.turns)} turns into its session.")
        for q, a in chat.turns[-6:]:
            print(f"   earlier  you: {q}\n            circuit: {a}")
    else:
        print("Starting from rest: it has read nothing yet.")
    if lines is not None:
        for line in lines:
            bad = strange(line)
            if bad:
                print(f"you:     {line}\n         not typed to it: it has no signal for {' '.join(map(repr, bad))}")
                continue
            reply, want = chat.say(line)
            print(f"you:     {line}\ncircuit: {reply}\n         {verdict(reply, want)}")
        return
    print("It only knows a small world of sentences; /sheet shows them. /help lists the commands. /quit leaves.\n")
    while True:
        try:
            line = input("you:     ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/q", "/exit"):
            break
        if line == "/help":
            print(HELP)
        elif line == "/sheet":
            print(SHEET)
        elif line == "/new":
            chat.new()
            print("         (a new session: by what it was taught, nothing told before this holds)")
        elif line == "/rest":
            chat.rest()
            print("         (every cell is back at rest)")
        elif line.startswith("/"):
            print("         (not a command; /help lists them)")
        elif strange(line):
            print(f"         (not typed to it: it has no signal for {' '.join(map(repr, strange(line)))}; numbers go in "
                  "words)")
        else:
            reply, want = chat.say(line)
            print(f"circuit: {reply}\n         {verdict(reply, want)}")
    print(f"Its charges are saved ({chat.read:,} characters read). The next chat carries on from here.")


# ------------------------------------------------------------------------------------ selftest
def check():
    ok_all = True

    def tell(label, good, note=""):
        nonlocal ok_all
        ok_all &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    keep = c3.NETS
    with tempfile.TemporaryDirectory() as tmp:
        c3.NETS = Path(tmp)
        try:
            X, _, _ = c3.practice_text(5, 2)
            cal = torch.from_numpy(X[:cl.CAL_B, :c3.CAL_T3].astype(np.int64))
            text = torch.from_numpy(X[:1, :200].astype(np.int64))
            same, step, worst = True, True, 0.0
            for name in ("C", "CH", "CK", "CKH", "GRU", "CA", "CT", "CM", "CF", "CFH", "CFB", "CFL", "CFR"):
                test = "cl5" if name in c5.ARMS else "cl6" if name in c6.ARMS else "cl7" if name in c7.ARMS else "cl3"
                size = 40_000 if test == "cl3" else 150_000
                arm = (c7.Arm if test in ("cl6", "cl7") else c5.Arm)(name, 3, "cpu", target=size, cal=cal)
                if test == "cl7":                            # as after practice: the loop cells drive something, the reset pulls
                    with torch.no_grad():
                        if arm.net.links.loop:
                            arm.net.links.l_out.normal_(0.0, 0.3)
                        if arm.net.links.reset:
                            arm.net.links.r_b.fill_(-0.1)
                torch.save(arm.net.state_dict(), net_file(test, name, 3))
                got = load(test, name, 3, target=size)
                with torch.no_grad():
                    a, sa = arm.run(text, arm.start(1))
                    b, sb = got.run(text, got.start(1))
                    same &= bool(torch.equal(a, b))
                    st, outs = got.start(1), []
                    for t in range(text.shape[1]):           # one character a call, as a chat runs it
                        lg, st = got.run(text[:, t:t + 1], st)
                        outs.append(lg[:, 0])
                    d = float((torch.stack(outs, 1) - b).abs().max())
                    worst = max(worst, d)
                    step &= d < 1e-4
            tell("1. a network saved and opened again gives the same numbers as the one that was saved, every arm", same)
            tell("2. read one character a call, as a chat reads, it gives what it gives reading the text at once", step,
                 f"largest difference in a logit {worst:.1e}")
            lines = cl.SAMPLE[:8]
            arm = load("cl3", "CH", 3, target=40_000)
            whole = Chat(arm)
            want_all = [whole.say(q) for q in lines]
            path = chat_file("cl3", "CH", 3)
            first = Chat(arm, path, rest=True)
            part = [first.say(q) for q in lines[:3]]
            second = Chat(load("cl3", "CH", 3, target=40_000), path)      # a new process would do exactly this
            part += [second.say(q) for q in lines[3:]]
            tell("3. a chat stopped after three lines and opened again from its saved charges replies as one that never "
                 "stopped", part == want_all and second.read == whole.read and len(second.turns) == len(lines),
                 f"{second.read} characters read")
            third = Chat(arm, path, rest=True)
            tell("4. --rest starts from rest whatever was saved", third.read == 0 and not third.turns
                 and all(torch.equal(v, arm.start(1)[k]) for k, v in third.st.items()))
            rights = [w for _, w in want_all]
            tell("5. the right reply is worked out for lines of its world, and none is claimed for other lines",
                 rights == cl.SAMPLE_WANT[:8] and Chat(arm).say("What is the time?")[1] is None
                 and Chat(arm).say("I get two more apples.")[1] is None, "a change to something never told has no right reply")
            tell("6. characters it has no signal for are caught before they are typed to it",
                 strange("I have 3 apples.") == ["3"] and not strange("No, my dog's name is Max.") and strange("a\nb") == ["\n"])
            same = True
            for name in ("TL", "L2"):
                Xc = tw.readers(3, cl.B, cl.CAL_T + 1)
                arm = cl.Arm(name, 3, "cpu", target=40_000, cal=torch.from_numpy(Xc[:cl.CAL_B, :cl.CAL_T].astype(np.int64)))
                torch.save(arm.net.state_dict(), net_file("cl1", name, 3))
                got = load("cl1", name, 3, target=40_000)
                with torch.no_grad():
                    same &= bool(torch.equal(arm.run(text, arm.start(1))[0], got.run(text, got.start(1))[0]))
                same &= Chat(got).say("Hello.")[1] == "Hello!"
            tell("7. CL1's arms open the same way", same)
            arm = load("cl6", "CF", 3, target=150_000)
            whole = Chat(arm)
            want_all = [whole.say(q) for q in lines]
            path = chat_file("cl6", "CF", 3)
            first = Chat(arm, path, rest=True)
            part = [first.say(q) for q in lines[:3]]
            second = Chat(load("cl6", "CF", 3, target=150_000), path)
            part += [second.say(q) for q in lines[3:]]
            moved = float((second.st["links"] - arm.start(1)["links"]).abs().max())
            tell("8. an arm with links that remember keeps its links in the saved charges: stopped after three lines and "
                 "opened again it replies as one that never stopped", part == want_all and second.read == whole.read
                 and torch.equal(second.st["links"], whole.st["links"]) and moved > 0,
                 f"largest move of a link from rest {moved:.3f} V")
            arm = load("cl7", "CFB", 3, target=150_000)
            whole = Chat(arm)
            want_all = [whole.say(q) for q in lines]
            path = chat_file("cl7", "CFB", 3)
            first = Chat(arm, path, rest=True)
            part = [first.say(q) for q in lines[:3]]
            second = Chat(load("cl7", "CFB", 3, target=150_000), path)
            part += [second.say(q) for q in lines[3:]]
            second.new()
            tell("9. an arm with links that loop keeps the bank's last outputs in the saved charges too, and /new (an empty "
                 "line) is typed to it as to the others", part == want_all and second.read == whole.read + 1
                 and "lread" in second.st and not second.turns)
        finally:
            c3.NETS = keep
    print("selftest " + ("passed" if ok_all else "FAILED"), flush=True)
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chat", choices=["chat", "say", "sheet", "check"])
    ap.add_argument("lines", nargs="*")
    ap.add_argument("--test", choices=sorted(RESULTS), default="cl3")
    ap.add_argument("--arm", default=None, help="cl3 and cl4: C, CH, CK, CKH, GRU (default C); cl1: TL, TH, GRU, L2 "
                    "(default L2); cl5: CA, CT, CM (default CA); cl6: CF, CFH (default CF); cl7: CFB, CFL, CFR "
                    "(default CFB)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--net", default=None, help="the trained network's file, if it is not where its test saved it")
    ap.add_argument("--rest", action="store_true")
    a = ap.parse_args()
    a.arm = a.arm or {"cl1": "L2", "cl5": "CA", "cl6": "CF", "cl7": "CFB"}.get(a.test, "C")
    if a.arm not in ARMS[a.test]:
        sys.exit(f"{a.test}'s arms are {', '.join(ARMS[a.test])}")
    torch.set_num_threads(2)
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    if a.cmd == "sheet":
        print(SHEET)
        return
    net = Path(a.net) if a.net else net_file(a.test, a.arm, a.seed)
    if not net.exists():
        sys.exit(f"no trained network at {net}: it is made by that test's marked runs, on the machine that ran them")
    talk(a.test, a.arm, a.seed, a.rest, a.lines if a.cmd == "say" else None, net)


if __name__ == "__main__":
    main()
