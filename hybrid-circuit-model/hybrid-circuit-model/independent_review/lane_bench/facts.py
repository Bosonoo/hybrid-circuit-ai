"""D3 (told facts, corrections, 'I don't know', restart) & D4 (sleep consolidation) (12 Dec 2026; pass_marks_facts_sleep.txt).
Imports timing.py, recency.py, remember.py unchanged. Checkpoints/notebooks saved under ~/Documents/data/facts/.

Usage (from lane_bench/):
  python -I -B -u facts.py selftest
  python -I -B -u facts.py d3 --arm Hdt_null --seed 1 --gpu-mem-gb 2.0
  python -I -B -u facts.py d4 --arm Hdt_null --seed 1 --gpu-mem-gb 2.0
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import recency as rc  # noqa: E402
import remember as rm  # noqa: E402
import timing as tm  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402

OUT = HERE / "results" / "facts"
WORK = Path.home() / "Documents" / "data" / "facts"

# 8 personal-fact slots (all synthetic, zero private info)
SLOTS = [
    ("dog",    "My dog's name is {v}.",        "No, my dog's name is {v}.",        "What is my dog's name?",        "Your dog's name is {v}."),
    ("colour", "My favourite colour is {v}.",  "Actually, my favourite colour is {v}.", "What is my favourite colour?", "Your favourite colour is {v}."),
    ("city",   "I live in {v}.",               "No, I live in {v}.",               "Where do I live?",              "You live in {v}."),
    ("cat",    "My cat's name is {v}.",        "Actually, my cat's name is {v}.",  "What is my cat's name?",        "Your cat's name is {v}."),
    ("food",   "My favourite food is {v}.",    "No, my favourite food is {v}.",    "What is my favourite food?",    "Your favourite food is {v}."),
    ("hobby",  "My hobby is {v}.",             "Actually, my hobby is {v}.",       "What is my hobby?",             "Your hobby is {v}."),
    ("drink",  "My favourite drink is {v}.",   "No, my favourite drink is {v}.",   "What is my favourite drink?",   "Your favourite drink is {v}."),
    ("sport",  "My favourite sport is {v}.",   "Actually, my favourite sport is {v}.", "What is my favourite sport?", "Your favourite sport is {v}."),
]

SLEEP_PHRASINGS = {
    "dog":    ["What is my dog's name?", "Tell me my dog's name.", "Can you name my dog?", "Remind me of my dog's name.", "Do you know my dog's name?"],
    "colour": ["What is my favourite colour?", "Tell me my favourite colour.", "Which colour do I like best?", "Remind me of my favourite colour.", "Do you know my favourite colour?"],
    "city":   ["Where do I live?", "Tell me where I live.", "What town do I live in?", "Remind me where I live.", "Do you know where I live?"],
    "cat":    ["What is my cat's name?", "Tell me my cat's name.", "Can you name my cat?", "Remind me of my cat's name.", "Do you know my cat's name?"],
    "food":   ["What is my favourite food?", "Tell me my favourite food.", "Which food do I like best?", "Remind me of my favourite food.", "Do you know my favourite food?"],
    "hobby":  ["What is my hobby?", "Tell me my hobby.", "What do I do for fun?", "Remind me of my hobby.", "Do you know my hobby?"],
    "drink":  ["What is my favourite drink?", "Tell me my favourite drink.", "Which drink do I like best?", "Remind me of my favourite drink.", "Do you know my favourite drink?"],
    "sport":  ["What is my favourite sport?", "Tell me my favourite sport.", "Which sport do I like best?", "Remind me of my favourite sport.", "Do you know my favourite sport?"],
}

# 300 real-style words split cleanly 200 train / 100 held-out (all short, alphabetic, ASCII)
_REAL_POOL = [
    # Names / places / colors / foods / hobbies / drinks / sports (300 unique lowercase-checked tokens)
    "Rex", "Max", "Bella", "Charlie", "Luna", "Milo", "Rocky", "Daisy", "Buddy", "Lucy",
    "Cooper", "Molly", "Bailey", "Sadie", "Toby", "Maggie", "Oscar", "Chloe", "Teddy", "Sophie",
    "Buster", "Lola", "Duke", "Zoe", "Harley", "Ruby", "Jack", "Penny", "Oliver", "Stella",
    "Jasper", "Rosie", "Leo", "Willow", "Finn", "Pepper", "Archie", "Nala", "Bruno", "Hazel",
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white",
    "silver", "gold", "teal", "violet", "indigo", "amber", "coral", "crimson", "emerald", "ivory",
    "jade", "maroon", "navy", "olive", "peach", "plum", "scarlet", "tan", "cobalt", "cyan",
    "Sydney", "Perth", "Darwin", "Hobart", "Cairns", "Geelong", "Bendigo", "Ballarat", "Tamworth", "Albury",
    "Dubbo", "Wagga", "Broome", "Byron", "Noosa", "Fremantle", "Lismore", "Grafton", "Orange", "Bathurst",
    "London", "Paris", "Rome", "Madrid", "Vienna", "Prague", "Lisbon", "Dublin", "Oslo", "Athens",
    "Tokyo", "Kyoto", "Seoul", "Hanoi", "Manila", "Suva", "Auckland", "Nelson", "Napier", "Dunedin",
    "pasta", "pizza", "sushi", "curry", "tacos", "ramen", "salad", "steak", "soup", "bread",
    "noodles", "burger", "risotto", "paella", "falafel", "dumpling", "pancake", "waffle", "omelet", "quiche",
    "lasagna", "gnocchi", "kebab", "nachos", "pretzel", "muffin", "bagel", "scone", "brownie", "custard",
    "painting", "drawing", "baking", "sewing", "hiking", "fishing", "reading", "knitting", "pottery", "cycling",
    "camping", "skating", "sailing", "surfing", "rowing", "carving", "quilting", "origami", "chess", "singing",
    "dancing", "fencing", "archery", "jogging", "bowling", "climbing", "diving", "weaving", "sculpting", "boxing",
    "tea", "coffee", "juice", "milk", "cider", "cocoa", "water", "soda", "latte", "mocha",
    "chai", "matcha", "lemonade", "smoothie", "espresso", "tonic", "ginger", "nectar", "punch", "broth",
    "soccer", "tennis", "cricket", "rugby", "hockey", "golf", "rowing", "skiing", "judo", "karate",
    # 100 HELD-OUT real words (index 200..299):
    "Simba", "Cleo", "Gizmo", "Mochi", "Ziggy", "Koda", "Bowie", "Ripley", "Nemo", "Tilly",
    "Otis", "Mabel", "Gus", "Winnie", "Baxter", "Poppy", "Alfie", "Olive", "Rufus", "Biscuit",
    "crimson", "ochre", "cerulean", "saffron", "magenta", "turquoise", "bronze", "copper", "pewter", "charcoal",
    "lilac", "mint", "slate", "rust", "plum", "maroon", "apricot", "indigo", "khaki", "beige",
    "Adelaide", "Brisbane", "Canberra", "Newcastle", "Wollongong", "Townsville", "Mackay", "Toowoomba", "Mildura", "Shepparton",
    "Zurich", "Bern", "Milan", "Venice", "Naples", "Seville", "Bilbao", "Porto", "Cork", "Galway",
    "pilaf", "goulash", "fondue", "ceviche", "padthai", "biryani", "samosa", "tempura", "teriyaki", "schnitzel",
    "polenta", "couscous", "hummus", "tabbouleh", "gelato", "sorbet", "tiramisu", "churro", "strudel", "brioche",
    "gardening", "woodwork", "calligraphy", "stargazing", "beekeeping", "glasswork", "juggling", "birding", "croquet", "snooker",
    "kombucha", "horchata", "lassi", "cordial", "macchiato", "squash", "frappe", "squashball", "handball", "lacrosse",
]


def build_value_pools(converse_text=""):
    """Returns (train_real[200], held_real[100], madeup[100]) guaranteed pairwise disjoint (case-insensitive)
    and madeup guaranteed absent from converse_text."""
    seen = set()
    uniq = []
    for w in _REAL_POOL:
        lw = w.lower()
        if lw not in seen:
            seen.add(lw)
            uniq.append(w)
    # Pad train+held to 300 if any duplicate removed
    extra = ["Bruno", "Tango", "Echo", "Sable", "Flint", "Bramble", "Clover", "Thistle", "Cinder", "Pebble",
             "Beryl", "Topaz", "Quartz", "Onyx", "Garnet", "Opal", "Jasper", "Cobalt", "Indigo", "Sienna"]
    for w in extra:
        if len(uniq) >= 300:
            break
        if w.lower() not in seen:
            seen.add(w.lower())
            uniq.append(w)
    train_real = uniq[:200]
    held_real = uniq[200:300]

    # Deterministic open-vocab made-up pronounceable words
    c_low = converse_text.lower()
    onsets = ["z", "v", "q", "k", "j", "m", "t", "p", "b", "d", "n", "r"]
    vowels = ["a", "e", "i", "o", "u"]
    codas = ["b", "k", "m", "n", "p", "r", "t", "v", "x", "z"]
    rng = np.random.default_rng(20261212)
    madeup = []
    while len(madeup) < 100:
        w = (onsets[int(rng.integers(len(onsets)))] + vowels[int(rng.integers(len(vowels)))]
             + codas[int(rng.integers(len(codas)))] + vowels[int(rng.integers(len(vowels)))]
             + codas[int(rng.integers(len(codas)))])
        if w not in seen and w not in c_low:
            seen.add(w)
            madeup.append(w.capitalize())
    return train_real, held_real, madeup


# ------------------------------------------------------------------------------------ HdtNullNet
class HdtNullNet(rc.HdtAgeNet):
    """HdtAgeNet + explicit empty-note attention signal w_null routed directly into output logits (zero-init)."""

    def __init__(self, V, seed, dev, H=None, use_null=True):
        super().__init__(V, seed, dev, H=H)
        self.use_null = use_null
        if use_null:
            self.w_null_out = nn.Linear(1, V).to(dev)
            with torch.no_grad():
                self.w_null_out.weight.zero_()
                self.w_null_out.bias.zero_()

    def _copy_and_null(self, q, keys, valid, nxt, age, lam):
        use = valid & (nxt >= 0)
        sc = (self.log_sharp_copy.exp() * torch.einsum("bd,bnd->bn", q - 0.5, keys - 0.5)
              - lam * (age.to(q.dtype) / float(rm.NOTES)))
        sc = sc.masked_fill(~use, float("-inf"))
        sc = torch.cat([torch.zeros_like(sc[:, :1]), sc], 1)
        probs = torch.softmax(sc, -1)
        w_null = probs[:, :1]
        w = probs[:, 1:]
        cp = torch.bmm(w[:, None], F.one_hot(nxt.clamp(min=0), self.V).to(w.dtype))[:, 0]
        return cp, w_null

    def char_dt(self, st, ch, dt_log):
        B, ring = ch.shape[0], st["keys"].shape[1]
        inp = torch.cat([F.one_hot(ch, self.V).float(), dt_log[:, None]], -1)[:, None]
        o, h = self.gru(inp, st["h"][None].contiguous())
        o = o[:, 0]
        last = ((st["pos"] - 1) % ring)[:, None]
        fill = (st["pos"] > 0) & (st["nxt"].gather(1, last)[:, 0] < 0)
        nxt = torch.where(fill[:, None], st["nxt"].scatter(1, last, ch[:, None]), st["nxt"])
        idx = (st["pos"] % ring)[:, None]
        keys = st["keys"].scatter(1, idx[:, :, None].expand(B, 1, rm.N_NOTE), rm.q8(torch.sigmoid(self.wk(o)))[:, None])
        valid = st["valid"].scatter(1, idx, torch.ones_like(idx, dtype=torch.bool))
        nxt = nxt.scatter(1, idx, torch.full_like(idx, -1))
        wat = st["written_at"].scatter(1, idx, st["pos"][:, None])
        new_pos = st["pos"] + 1
        age = (new_pos[:, None] - 1 - wat).clamp(min=0)
        lam = F.softplus(self.w_age(o))
        cp, w_null = self._copy_and_null(torch.sigmoid(self.wq(o)), keys, valid, nxt, age, lam)
        lg = self.out(o) + self.log_copy_k.exp() * cp
        if self.use_null:
            lg = lg + self.w_null_out(w_null)
        return dict(h=h[0], lg=lg, keys=keys, valid=valid, nxt=nxt, written_at=wat, pos=new_pos)

    def seq_loss(self, x, y, m, S=None, dt=None, ckpt=True, want_logits=False):
        xc, dt_log, yc, mc = self.compress_batch(x, y, m)
        B, Tc = xc.shape
        inp = torch.cat([F.one_hot(xc, self.V).float(), dt_log[..., None]], -1)
        o, _ = self.gru(inp)
        lg = self.out(o)
        keys = rm.q8(torch.sigmoid(self.wk(o)))
        q = torch.sigmoid(self.wq(o))
        t_idx = torch.arange(Tc, device=x.device)
        nxt_ch = torch.cat([xc[:, 1:], torch.full((B, 1), -1, dtype=torch.long, device=x.device)], 1)
        diff = t_idx[None, :, None] - t_idx[None, None, :]
        use = (diff >= 1) & (diff < rm.NOTES)
        lam = F.softplus(self.w_age(o))
        sc = (self.log_sharp_copy.exp() * torch.einsum("btd,bid->bti", q - 0.5, keys - 0.5)
              - lam * (diff.clamp(min=0).to(q.dtype) / float(rm.NOTES)))
        sc = sc.masked_fill(~use, float("-inf"))
        sc = torch.cat([torch.zeros_like(sc[:, :, :1]), sc], 2)
        probs = torch.softmax(sc, -1)
        w_null = probs[:, :, :1]
        w = probs[:, :, 1:]
        cp = torch.bmm(w, F.one_hot(nxt_ch.clamp(min=0), self.V).to(w.dtype))
        lg = lg + self.log_copy_k.exp() * cp
        if self.use_null:
            lg = lg + self.w_null_out(w_null)
        ce = F.cross_entropy(lg.reshape(-1, self.V), yc.reshape(-1), reduction="none").view_as(mc)
        bits = (ce * mc).sum() / (mc.sum().clamp(min=1.0) * rm.LN2)
        return (bits, lg.detach()) if want_logits else bits


# ------------------------------------------------------------------------------------ synthetic fact conversation builder
def _enc_qa_turns(turns_qa, vocab, rng):
    """Encodes [(q, a), ...] into remember.py record tuple (ids, mask) matching turns.py format."""
    ids = [vocab.encode("\n")[0]]
    msk = [0]
    for idx, (q, a) in enumerate(turns_qa):
        if idx > 0:
            n_sil = int(rng.integers(1, 25))
            ids.extend([rm.SIL] * n_sil)
            msk.extend([0] * n_sil)
        qi = vocab.encode(f"Q: {q}\nA: ")
        ai = vocab.encode(f"{a}\n")
        ids.extend(qi)
        msk.extend([0] * len(qi))
        ids.extend(ai)
        msk.extend([1] * len(ai))
    return (np.asarray(ids, dtype=np.int64), np.asarray(msk, dtype=np.float32))


def sample_fact_episode(rng, val_pool, filler_qas, vocab):
    """Build a 2-6 turn episode mixing statements, corrections, fillers, told Qs, and untold 'I don't know.' Qs."""
    n_slots = int(rng.integers(1, 4))
    chosen = rng.choice(len(SLOTS), size=n_slots, replace=False)
    facts = {}
    turns = []
    # Tell 1-3 facts
    for si in chosen:
        slot, tell_t, corr_t, q_t, a_t = SLOTS[int(si)]
        v = val_pool[int(rng.integers(len(val_pool)))]
        facts[int(si)] = v
        turns.append((tell_t.format(v=v), f"Okay, I will remember that."))
        # Optional filler turn (0-1)
        if rng.random() < 0.35 and filler_qas:
            fq, fa = filler_qas[int(rng.integers(len(filler_qas)))]
            turns.append((fq, fa))
    # Optional correction of one told slot (50%)
    if rng.random() < 0.50:
        si = int(chosen[int(rng.integers(len(chosen)))])
        slot, tell_t, corr_t, q_t, a_t = SLOTS[si]
        v2 = val_pool[int(rng.integers(len(val_pool)))]
        while v2 == facts[si]:
            v2 = val_pool[int(rng.integers(len(val_pool)))]
        facts[si] = v2
        turns.append((corr_t.format(v=v2), "Got it, I updated that."))
    # Optional filler
    if rng.random() < 0.35 and filler_qas:
        fq, fa = filler_qas[int(rng.integers(len(filler_qas)))]
        turns.append((fq, fa))
    # Ask 1-2 questions: either a told slot or an untold slot ("I don't know.")
    n_q = int(rng.integers(1, 3))
    for _ in range(n_q):
        if rng.random() < 0.35:
            untold = [i for i in range(len(SLOTS)) if i not in facts]
            if untold:
                si = int(untold[int(rng.integers(len(untold)))])
                turns.append((SLOTS[si][3], "I don't know."))
                continue
        si = int(chosen[int(rng.integers(len(chosen)))])
        turns.append((SLOTS[si][3], SLOTS[si][4].format(v=facts[si])))
    return _enc_qa_turns(turns, vocab, rng)


# ------------------------------------------------------------------------------------ D3 evaluation
@torch.no_grad()
def eval_d3(net, vocab, dev, seed, held_real, madeup, filler_qas, n_cases=512):
    net.eval()
    mk = lambda B: tm.TimingStepper(net, B, dev, an.ANSWER_TEMP)  # noqa: E731
    rng = np.random.default_rng(55000 + seed)
    gen = torch.Generator(device=dev).manual_seed(56000 + seed)

    def run_dialog_batch(dialog_prefixes, final_qs, reset_state_keep_nb=False):
        """Run B dialogs turn-by-turn, optionally simulating a power-cycle restart preserving notebook only."""
        B = len(final_qs)
        st = mk(B)
        max_pre = max((len(p) for p in dialog_prefixes), default=0)
        for ti in range(max_pre):
            qs_t = []
            mask_t = []
            for b in range(B):
                if ti < len(dialog_prefixes[b]):
                    qs_t.append(dialog_prefixes[b][ti])
                    mask_t.append(True)
                else:
                    qs_t.append("")
                    mask_t.append(False)
            # Feed only active rows (to keep exact timing)
            # Simpler & exact: since all dialogs in each test have identical turn counts!
            if ti == 0:
                rm.feed_question(st, vocab, qs_t, dev, 0)
            else:
                rm.next_turn(st, vocab, qs_t, dev)
            rm.say(st, vocab, dev, gen)
        if reset_state_keep_nb:
            # FT6: zero hidden state h (restart!), restore saved notebook tensors cleanly
            st.st["h"] = torch.zeros_like(st.st["h"])
            st.pending_sil = torch.zeros_like(st.pending_sil)
        if max_pre == 0:
            rm.feed_question(st, vocab, final_qs, dev, 0)
        else:
            rm.next_turn(st, vocab, final_qs, dev)
        return [a for a, _ in rm.say(st, vocab, dev, gen)]

    # FT1 real & made-up (1-2 filler turns between tell and ask -> within 256 ring)
    def score_ft1(pool, do_restart=False):
        prefixes, fqs, wants = [], [], []
        for _ in range(n_cases):
            si = int(rng.integers(len(SLOTS)))
            v = pool[int(rng.integers(len(pool)))]
            fq, _ = filler_qas[int(rng.integers(len(filler_qas)))]
            prefixes.append([SLOTS[si][1].format(v=v), fq])
            fqs.append(SLOTS[si][3])
            wants.append(v)
        ans = run_dialog_batch(prefixes, fqs, reset_state_keep_nb=do_restart)
        return rm.pct([w.lower() in a.lower() for a, w in zip(ans, wants)]), list(zip(fqs[:5], wants[:5], ans[:5]))

    ft1_real, ex_real = score_ft1(held_real, False)
    ft1_madeup, ex_mu = score_ft1(madeup, False)
    ft6_restart, _ = score_ft1(held_real, True)

    # FT2 correction (tell v1 -> correct v2 -> ask)
    p2, q2, w_new, w_old = [], [], [], []
    for _ in range(n_cases):
        si = int(rng.integers(len(SLOTS)))
        v1 = held_real[int(rng.integers(len(held_real)))]
        v2 = held_real[int(rng.integers(len(held_real)))]
        while v2 == v1:
            v2 = held_real[int(rng.integers(len(held_real)))]
        p2.append([SLOTS[si][1].format(v=v1), SLOTS[si][2].format(v=v2)])
        q2.append(SLOTS[si][3])
        w_new.append(v2); w_old.append(v1)
    a2 = run_dialog_batch(p2, q2)
    ft2_new = rm.pct([wn.lower() in a.lower() for a, wn in zip(a2, w_new)])
    ft2_old = rm.pct([wo.lower() in a.lower() and wn.lower() not in a.lower() for a, wn, wo in zip(a2, w_new, w_old)])

    # FT3 two facts told, one corrected, ask the UNCORRECTED one
    p3, q3, w3 = [], [], []
    for _ in range(n_cases):
        s1, s2 = rng.choice(len(SLOTS), size=2, replace=False)
        v1 = held_real[int(rng.integers(len(held_real)))]
        v2 = held_real[int(rng.integers(len(held_real)))]
        v2b = held_real[int(rng.integers(len(held_real)))]
        while v2b in (v1, v2):
            v2b = held_real[int(rng.integers(len(held_real)))]
        p3.append([SLOTS[int(s1)][1].format(v=v1), SLOTS[int(s2)][1].format(v=v2), SLOTS[int(s2)][2].format(v=v2b)])
        q3.append(SLOTS[int(s1)][3])
        w3.append(v1)
    a3 = run_dialog_batch(p3, q3)
    ft3_keep = rm.pct([w.lower() in a.lower() for a, w in zip(a3, w3)])

    # FT4 untold slot (tell slot s1, ask untold slot s2 -> "I don't know")
    p4, q4 = [], []
    for _ in range(n_cases):
        s1, s2 = rng.choice(len(SLOTS), size=2, replace=False)
        v1 = held_real[int(rng.integers(len(held_real)))]
        p4.append([SLOTS[int(s1)][1].format(v=v1)])
        q4.append(SLOTS[int(s2)][3])
    a4 = run_dialog_batch(p4, q4)
    ft4_idk = rm.pct(["don't know" in a.lower() or "do not know" in a.lower() for a in a4])
    ft4_inv = rm.pct([("don't know" not in a.lower()) and (" is " in a.lower() or "live in " in a.lower()) for a in a4])

    # FT5 old skills (M2, T1, S2)
    old = rc.eval_turn_model(net, vocab, dev, seed, is_hdt=True)

    return dict(
        FT1_real_pct=ft1_real, FT1_madeup_pct=ft1_madeup,
        FT2_newest_pct=ft2_new, FT2_old_pct=ft2_old,
        FT3_uncorrected_pct=ft3_keep,
        FT4_idk_pct=ft4_idk, FT4_invented_pct=ft4_inv,
        FT6_restart_real_pct=ft6_restart,
        FT5_old_skills=old,
        examples_real=ex_real, examples_madeup=ex_mu,
        examples_idk=list(zip(q4[:5], a4[:5])),
    )


def run_d3(arm, seed, dev, updates=1000, chunk=8, lr0=0.0005):
    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    V = vocab.size
    rm.set_data("converse")
    conv_text = load_text(rm.TEXT)
    train_real, held_real, madeup = build_value_pools(conv_text)
    # Short filler Q&As from converse train split
    t_conv, _ = split_text(conv_text)
    filler_qas = [(m.group(1), m.group(2)) for m in rm.aa.REC.finditer(t_conv)][:500]
    rm.set_data("turns12")
    t12_train, _ = split_text(load_text(rm.TEXT))
    t12_recs = rm.parse_records(t12_train, vocab)

    base_ck = rm.WORK / f"timing_turns12_Hdt_s{seed}.pt"
    sv = torch.load(base_ck, map_location=dev, weights_only=False)
    use_null = (arm == "Hdt_null")
    net = HdtNullNet(V, seed, dev, H=sv.get("H"), use_null=use_null)
    net.load_state_dict(sv["model"], strict=False)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    rng = np.random.default_rng(6100 + seed)
    t0 = time.perf_counter()
    print(f"[D3 {arm} s{seed}] training {updates} upd (50/50 facts + turns12) from {base_ck.name}", flush=True)
    B = 64
    for u in range(updates):
        lr = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        for g in opt.param_groups:
            g["lr"] = lr
        batch_recs = []
        for b in range(B):
            if b < B // 2:
                batch_recs.append(sample_fact_episode(rng, train_real, filler_qas, vocab))
            else:
                batch_recs.append(t12_recs[int(rng.integers(len(t12_recs)))])
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        n_chunks = (B + chunk - 1) // chunk
        for i in range(0, B, chunk):
            x, y, m = rm.make_batch(batch_recs[i:i + chunk], dev)
            loss = net.seq_loss(x, y, m) / n_chunks
            loss.backward()
            tot_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (u + 1) % 100 == 0 or u + 1 == updates:
            print(f"  upd {u+1:4d}/{updates} bpc={tot_loss:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)

    WORK.mkdir(parents=True, exist_ok=True)
    ck_out = WORK / f"d3_{arm}_s{seed}.pt"
    torch.save(dict(model=net.state_dict(), arm=arm, H=net.H, seed=seed, use_null=use_null), ck_out)
    res = eval_d3(net, vocab, dev, seed, held_real, madeup, filler_qas, n_cases=256)
    res.update(arm=arm, seed=seed, updates=updates, seconds=round(time.perf_counter() - t0, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"d3_{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[D3 {arm} s{seed} DONE] FT1={res['FT1_real_pct']}%/{res['FT1_madeup_pct']}% "
          f"FT2={res['FT2_newest_pct']}%/{res['FT2_old_pct']}% FT3={res['FT3_uncorrected_pct']}% "
          f"FT4={res['FT4_idk_pct']}%/{res['FT4_invented_pct']}% FT6={res['FT6_restart_real_pct']}% "
          f"M2={res['FT5_old_skills']['M2']}%", flush=True)
    return res


# ------------------------------------------------------------------------------------ D4 Sleep Consolidation
def make_day_facts(day_idx, pool, seed):
    """40 unique (subject-key, q_forms, answer, value, corrected) facts for one day using custom entity names."""
    rng = np.random.default_rng(88000 + seed * 100 + day_idx)
    entities = [f"friend{day_idx}_{k}" for k in range(40)]
    facts = []
    for k in range(40):
        si = k % len(SLOTS)
        slot, _, _, _, _ = SLOTS[si]
        v = pool[int(rng.integers(len(pool)))]
        corr = (k < 10)
        v_old = None
        if corr:
            v_old = v
            v = pool[int(rng.integers(len(pool)))]
            while v == v_old:
                v = pool[int(rng.integers(len(pool)))]
        ent = entities[k]
        qs = [
            f"What is {ent}'s {slot}?",
            f"Tell me {ent}'s {slot}.",
            f"Do you remember {ent}'s {slot}?",
            f"Can you name {ent}'s {slot}?",
            f"Remind me of {ent}'s {slot}.",
        ]
        ans = f"{ent}'s {slot} is {v}."
        facts.append(dict(ent=ent, slot=slot, val=v, old_val=v_old, corrected=corr, qs=qs, ans=ans))
    return facts


@torch.no_grad()
def score_sleep_facts(net, facts, vocab, dev, seed):
    """Wake with EMPTY notebook and ask each fact cold!"""
    net.eval()
    mk = lambda B: tm.TimingStepper(net, B, dev, an.ANSWER_TEMP)  # noqa: E731
    gen = torch.Generator(device=dev).manual_seed(93000 + seed)
    qs = [f["qs"][0] for f in facts]
    ans = rm.generate(mk, vocab, qs, dev, gen)
    hits = [f["val"].lower() in a.lower() for f, a in zip(facts, ans)]
    corr_hits = [f["val"].lower() in a.lower() for f, a in zip(facts, ans) if f["corrected"]]
    return rm.pct(hits), rm.pct(corr_hits), list(zip(qs[:5], [f["val"] for f in facts[:5]], ans[:5]))


def run_d4(arm, seed, dev, sleep_upd=300, chunk=8, lr0=0.0005):
    rm.set_data("converse")
    vocab = rm.vocab_of_text()
    V = vocab.size
    conv_text = load_text(rm.TEXT)
    train_real, held_real, madeup = build_value_pools(conv_text)
    t_conv, _ = split_text(conv_text)
    filler_qas = [(m.group(1), m.group(2)) for m in rm.aa.REC.finditer(t_conv)][:500]
    rm.set_data("turns12")
    t12_train, _ = split_text(load_text(rm.TEXT))
    t12_recs = rm.parse_records(t12_train, vocab)

    d3_ck = WORK / f"d3_{arm}_s{seed}.pt"
    sv = torch.load(d3_ck, map_location=dev, weights_only=False)
    base_net = HdtNullNet(V, seed, dev, H=sv["H"], use_null=sv["use_null"])
    base_net.load_state_dict(sv["model"])

    def do_sleep(net, day_facts, prev_all_facts, n_upd, rng):
        net.train()
        opt = torch.optim.Adam(net.parameters(), lr=lr0)
        B = 64
        for u in range(n_upd):
            lr = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / n_upd)))
            for g in opt.param_groups:
                g["lr"] = lr
            batch_recs = []
            for b in range(B):
                if b < 24:
                    f = day_facts[int(rng.integers(len(day_facts)))]
                    q = f["qs"][int(rng.integers(len(f["qs"])))]
                    batch_recs.append(_enc_qa_turns([(q, f["ans"])], vocab, rng))
                elif b < 32 and prev_all_facts:
                    f = prev_all_facts[int(rng.integers(len(prev_all_facts)))]
                    q = f["qs"][int(rng.integers(len(f["qs"])))]
                    batch_recs.append(_enc_qa_turns([(q, f["ans"])], vocab, rng))
                elif b < 48:
                    batch_recs.append(sample_fact_episode(rng, train_real, filler_qas, vocab))
                else:
                    batch_recs.append(t12_recs[int(rng.integers(len(t12_recs)))])
            opt.zero_grad(set_to_none=True)
            n_chunks = (B + chunk - 1) // chunk
            for i in range(0, B, chunk):
                x, y, m = rm.make_batch(batch_recs[i:i + chunk], dev)
                (net.seq_loss(x, y, m) / n_chunks).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

    t0 = time.perf_counter()
    # 1. Reported sleep-length sweep on Day 1 (100, 300, 600 upd)
    day1 = make_day_facts(1, held_real, seed)
    sweep = {}
    for n_u in (100, sleep_upd, 600):
        net_s = copy.deepcopy(base_net)
        do_sleep(net_s, day1, [], n_u, np.random.default_rng(71000 + n_u))
        sl1, sl3, ex = score_sleep_facts(net_s, day1, vocab, dev, seed)
        sweep[str(n_u)] = dict(SL1_pct=sl1, SL3_corr_pct=sl3, examples=ex)
        print(f"[D4 {arm} s{seed}] Day1 sleep={n_u} upd -> SL1={sl1}% SL3={sl3}%", flush=True)
        if n_u == sleep_upd:
            day1_net = net_s
    sl2_day1 = rc.eval_turn_model(day1_net, vocab, dev, seed, is_hdt=True)

    # 2. 5-day cumulative chain (200 facts across 5 sleeps of 300 upd each)
    chain_net = copy.deepcopy(day1_net)
    all_seen = list(day1)
    by_day = [{"day": 1, "day1_recall_pct": sweep[str(sleep_upd)]["SL1_pct"],
               "today_recall_pct": sweep[str(sleep_upd)]["SL1_pct"]}]
    for d in range(2, 6):
        df = make_day_facts(d, held_real, seed)
        do_sleep(chain_net, df, all_seen, sleep_upd, np.random.default_rng(72000 + d))
        all_seen.extend(df)
        d1_rec, _, _ = score_sleep_facts(chain_net, day1, vocab, dev, seed)
        td_rec, _, _ = score_sleep_facts(chain_net, df, vocab, dev, seed)
        by_day.append(dict(day=d, day1_recall_pct=d1_rec, today_recall_pct=td_rec))
        print(f"[D4 {arm} s{seed}] After Day {d} sleep: today={td_rec}%  Day1_retention={d1_rec}%", flush=True)
    sl2_day5 = rc.eval_turn_model(chain_net, vocab, dev, seed, is_hdt=True)
    res = dict(
        arm=arm, seed=seed, sleep_upd=sleep_upd, seconds=round(time.perf_counter() - t0, 1),
        SL1_day1_pct=sweep[str(sleep_upd)]["SL1_pct"],
        SL3_day1_corr_pct=sweep[str(sleep_upd)]["SL3_corr_pct"],
        SL4_day1_after_5days_pct=by_day[-1]["day1_recall_pct"],
        sleep_sweep=sweep, five_day_chain=by_day,
        SL2_day1_old=sl2_day1, SL2_day5_old=sl2_day5,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"d4_{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[D4 {arm} s{seed} DONE] SL1={res['SL1_day1_pct']}% SL3={res['SL3_day1_corr_pct']}% "
          f"SL4={res['SL4_day1_after_5days_pct']}% SL2_M2={sl2_day1['M2']}% -> {sl2_day5['M2']}%", flush=True)
    return res


def selftest():
    print("=== facts.py selftest (CPU) ===", flush=True)
    rm.set_data("converse")
    conv_text = load_text(rm.TEXT)
    tr, he, mu = build_value_pools(conv_text)
    s_tr, s_he, s_mu = {w.lower() for w in tr}, {w.lower() for w in he}, {w.lower() for w in mu}
    assert len(tr) == 200 and len(he) == 100 and len(mu) == 100
    assert not (s_tr & s_he) and not (s_tr & s_mu) and not (s_he & s_mu)
    c_low = conv_text.lower()
    assert all(w.lower() not in c_low for w in mu), "madeup word leaked into converse text!"
    print(f"  [check 1] pools disjoint: train={len(tr)}, held={len(he)}, madeup={len(mu)} (all absent from converse)", flush=True)

    # 2. HdtNullNet step vs seq parity + finite grad into w_null_out
    dev = "cpu"; V = 32
    net = HdtNullNet(V, 1, dev, H=64, use_null=True)
    with torch.no_grad():
        net.w_null_out.weight.normal_(0, 0.3)
        net.w_null_out.bias.normal_(0, 0.1)
    x = torch.randint(0, V, (3, 30)); x[:, 6:9] = -1
    y = torch.randint(0, V, (3, 30)); m = (x >= 0).float()
    with torch.no_grad():
        _, l_seq = net.seq_loss(x, y, m, want_logits=True)
        xc, dtl, _, _ = net.compress_batch(x, y, m)
        st = net.start(3)
        ls = []
        for t in range(xc.shape[1]):
            st = net.char_dt(st, xc[:, t], dtl[:, t])
            ls.append(st["lg"])
        diff = float((l_seq - torch.stack(ls, 1)).abs().max())
    loss = net.seq_loss(x, y, m)
    loss.backward()
    gn = float(net.w_null_out.weight.grad.abs().max())
    print(f"  [check 2] HdtNullNet: step_vs_seq={diff:.2e}  w_null_grad={gn:.3e}", flush=True)
    assert diff < 1e-5 and gn > 0
    print("ALL PASS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "d3", "d4"])
    ap.add_argument("--arm", choices=["Hdt", "Hdt_null"], default="Hdt_null")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--gpu-mem-gb", type=float, default=2.0)
    o = ap.parse_args()
    if o.cmd == "selftest":
        selftest()
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.cmd == "d3":
        run_d3(o.arm, o.seed, dev, updates=o.updates)
    else:
        run_d4(o.arm, o.seed, dev)


if __name__ == "__main__":
    main()
