"""Text-only local inspection of a single M3 v2c circuit. No saved conversations."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cg_stream_check as stream
from cg_native_facts import NATIVE_KEEP, SEEDS, WORK, keep_only, rm, setup, write_json
from cg_hold_revision import HELD, factory
import d3_facts as d3

OUT = HERE / "results" / "cg_chat"


class Conversation:
    def __init__(self, variant, seed, dev, graph):
        self.core, self.vocab = stream.load_snapshot("M", seed, variant, dev)
        self.mk = factory(self.core, graph and dev == "cuda")
        self.keep = NATIVE_KEEP + (HELD if variant == "r1" else ())
        self.dev = dev
        self.seed = 72000 + seed
        self.clear()

    def clear(self):
        self.st = self.mk(1)
        self.generator = torch.Generator(device=self.dev).manual_seed(self.seed)
        self.last = None

    def restart(self):
        with keep_only(self.keep):
            d3.restart(self.st, self.mk, 1)
        self.last = None

    @torch.no_grad()
    def ask(self, text, gap=None):
        if self.last is None:
            rm.feed_question(self.st, self.vocab, [text], self.dev, 0)
        else:
            seconds = time.monotonic() - self.last if gap is None else gap
            ticks = max(0, round(seconds / stream.talk.CHAR_S))
            rm.next_turn(self.st, self.vocab, [text], self.dev, ticks)
        reply, ended = rm.say(self.st, self.vocab, self.dev, self.generator)[0]
        self.last = time.monotonic()
        return reply if ended else reply + " ..."


def demonstrate(session, show=False):
    replies = []
    for i, prompt in enumerate(("My dog's name is Rex.", "What is my dog's name?",
                                "No, my dog's name is Max.", "What is my dog's name?")):
        if i == 3:
            before = {k: t.clone() for k, t in session.st.st.items()}
            session.restart()
            empty = session.mk(1).st
            for k, t in session.st.st.items():
                assert torch.equal(t, (before if k in session.keep else empty)[k]), k
            if show:
                print("[Memory retained, transient state reset]")
        reply = session.ask(prompt, 1.)
        replies.append(reply)
        if show:
            print("You:", prompt, "\nCircuit:", reply)
    session.clear()
    assert all(torch.equal(t, empty[k]) for k, t in session.st.st.items())
    named = d3.has(replies[1], "Rex")
    corrected = d3.has(replies[3], "Max")
    return dict(replies=len(replies), restart=True, full_clear=True, named=named,
                corrected=corrected, obsolete=d3.has(replies[3], "Rex"))


def chat(session):
    print("One small experimental circuit. It can give wrong answers.")
    print("Try telling it a dog's name, asking for it, then correcting it.")
    print("Use /new to clear everything, /restart to keep only memory, or /quit to leave.")
    print("The program stores no transcript. Closing it discards the state.")
    while True:
        try:
            prompt = input("\nYou: ").strip()
            if not prompt or prompt == "/quit":
                return
            if prompt == "/new":
                session.clear()
                print("Cleared.")
            elif prompt == "/restart":
                session.restart()
                print("Kept the memory cells and reset the rest.")
            else:
                print("Circuit:", session.ask(prompt))
        except (EOFError, KeyboardInterrupt):
            return


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", nargs="?", choices=("chat", "demo", "check"), default="chat")
    ap.add_argument("--variant", choices=("fresh", "r1"), default="fresh")
    ap.add_argument("--seed", type=int, choices=SEEDS, default=1)
    ap.add_argument("--gpu-mem-gb", type=float, default=4.8)
    ap.add_argument("--no-graph", action="store_true")
    a = ap.parse_args()
    dev = setup(a)
    seeds = SEEDS if a.mode == "check" else (a.seed,)
    results = []
    for seed in seeds:
        path = WORK / (f"cf1r_M_s{seed}.pt" if a.variant == "r1" else f"cf1_M_fresh_s{seed}.pt")
        if not path.exists():
            ap.error(f"Missing {path.name} under the local TALK_DATA/chatgpt-v1 folder.")
        print(f"M3 v2c | {a.variant} | seed {seed} | {dev}", flush=True)
        session = Conversation(a.variant, seed, dev, not a.no_graph)
        if a.mode == "chat":
            chat(session)
        else:
            stats = dict(seed=seed, **demonstrate(session, a.mode == "demo"))
            results.append(stats)
            if a.mode == "check":
                print(json.dumps(stats))
        del session
    if a.mode == "check":
        write_json(dict(variant=a.variant, device=dev, seeds=results), OUT / f"{a.variant}.json")


if __name__ == "__main__":
    main()
