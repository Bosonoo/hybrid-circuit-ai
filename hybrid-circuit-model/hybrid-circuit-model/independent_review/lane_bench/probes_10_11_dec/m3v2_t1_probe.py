"""Diagnostic probe for M3 v2 HybridMemoryCMOSLM Seed 1 (T1 follow-ups, learned memory params,
and zero-shot neurogenesis scaling K_eng = 96 -> 192 / recency tuning probe!)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

LANE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LANE))

import answer as an  # noqa: E402
import native_mem_lm_v2 as nm2  # noqa: E402
import remember as rm  # noqa: E402
import turns as tn  # noqa: E402


@torch.no_grad()
def main():
    dev = "cuda"
    rm.set_data("converse")
    vocab = rm.vocab_of_text()
    ck = nm2.ckpt_path("turns12", 1)
    sv = torch.load(ck, map_location=dev, weights_only=False)
    net = nm2.HybridMemoryCMOSLM(vocab.size, 1, dev, width=sv["W"])
    net.load_state_dict(sv["model"])
    net.eval()

    tau, bqc, bqs, wrc, wrs, nc, ns, dec, _ = net._eng_scalars(torch.float32)
    print(f"LEARNED PARAMS: tau={float(tau):.2f} bqc={float(bqc):.2f} bqs={float(bqs):.2f} "
          f"wrc={float(wrc):.2f} wrs={float(wrs):.2f} nc={float(nc):.2f} ns={float(ns):.2f} "
          f"dec={float(dec):.4f} (half-life={0.693/float(dec):.1f} writes)", flush=True)
    print(f"GAINS: beta={float(net.beta):.2f} eng_k={float(net.log_eng_k.exp()):.2f} "
          f"sp_k={float(net.log_sp_k.exp()):.2f} dt_gain={float(torch.sigmoid(net.dt_gain)):.3f}", flush=True)

    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    T_f = [q for q in tests if q["set"] == "new pairing" and q.get("cat") in tn.FOLLOW]
    gen = torch.Generator(device=dev).manual_seed(9101)
    st = nm2.NativeStepperV2(net, len(T_f), dev, an.ANSWER_TEMP)
    rm.feed_question(st, vocab, [q["other_pattern_q"] for q in T_f], dev, 0)
    a1 = [a for a, _ in rm.say(st, vocab, dev, gen)]
    t1_hits_a1 = [an.mentions(a, q["words"]) for a, q in zip(a1, T_f)]
    rm.next_turn(st, vocab, [tn.FOLLOW[q["cat"]][q["pattern"]] for q in T_f], dev)
    a2 = [a for a, _ in rm.say(st, vocab, dev, gen)]
    t1_hits_a2 = [an.mentions(a, q["words"]) for a, q in zip(a2, T_f)]

    # Breakdown: when Turn 1 named the subject vs missed it!
    a1_ok = [h2 for h1, h2 in zip(t1_hits_a1, t1_hits_a2) if h1]
    a1_no = [h2 for h1, h2 in zip(t1_hits_a1, t1_hits_a2) if not h1]
    print(f"T1 OVERALL: {100*sum(t1_hits_a2)/len(t1_hits_a2):.2f}% | "
          f"Turn1 named={100*sum(t1_hits_a1)/len(t1_hits_a1):.1f}% -> T1 given T1_named={100*sum(a1_ok)/max(1,len(a1_ok)):.1f}%, "
          f"given T1_missed={100*sum(a1_no)/max(1,len(a1_no)):.1f}%", flush=True)
    print(f"FOLLOW-UP STATE: mean_gw={float(st.st['prev_gw_eng'].mean()):.3f}  "
          f"occ_mean={float(st.st['E_occ'].mean()):.3f}  "
          f"rec min/med/max={float(st.st['E_rec'].min()):.3f}/{float(st.st['E_rec'].median()):.3f}/{float(st.st['E_rec'].max()):.3f}", flush=True)

    # Check if failures are spelling corruption, wrong subject, or pronoun ("It...")!
    pronoun_cnt = sum(1 for a, h in zip(a2, t1_hits_a2) if (not h) and a.lower().startswith(("it ", "it'", "they ", "yes, it", "no, it")))
    print(f"FAILED T1 STARTING WITH PRONOUN ('It'/'They'): {pronoun_cnt}/{len(t1_hits_a2)-sum(t1_hits_a2)}", flush=True)
    for i in range(16):
        q, x1, x2, h = T_f[i], a1[i], a2[i], t1_hits_a2[i]
        print(f"  [{'OK' if h else 'XX'}] Q1:{q['other_pattern_q'][:28]:28s} | A1:{x1[:28]:28s} | FQ:{tn.FOLLOW[q['cat']][q['pattern']][:20]:20s} -> {x2[:44]}", flush=True)

    # Also test: what is T1 & M2 if we ablate M_ctx vs DGHopfieldEngram vs M_sp individually?
    print("\n=== ABLATION: WHICH MEMORY FABRIC CARRIES M2, new_subj, AND T1? ===", flush=True)
    orig_eng_k = net.log_eng_k.data.clone()
    orig_sp_k = net.log_sp_k.data.clone()
    for tag, ek, sk in [("Full M3 v2", orig_eng_k, orig_sp_k),
                        ("No eng_spell (Delta M_sp only)", torch.tensor(-30.0, dtype=torch.float64, device=dev), orig_sp_k),
                        ("No M_sp (Engram spell only)", orig_eng_k, torch.tensor(-30.0, dtype=torch.float64, device=dev))]:
        net.log_eng_k.data.copy_(ek)
        net.log_sp_k.data.copy_(sk)
        g = torch.Generator(device=dev).manual_seed(9101)
        mk = lambda B: nm2.NativeStepperV2(net, B, dev, an.ANSWER_TEMP)
        T_p = [q for q in tests if q["set"] == "new pairing"]
        T_s = [q for q in tests if q["set"] == "new subject"]
        m2 = rm.pct([an.mentions(a, q["words"]) for a, q in zip(rm.generate(mk, vocab, [q["q"] for q in T_p], dev, g), T_p)])
        ns_ = rm.pct([an.mentions(a, q["words"]) for a, q in zip(rm.generate(mk, vocab, [q["q"] for q in T_s], dev, g), T_s)])
        st_ = mk(len(T_f))
        rm.feed_question(st_, vocab, [q["other_pattern_q"] for q in T_f], dev, 0)
        rm.say(st_, vocab, dev, g)
        rm.next_turn(st_, vocab, [tn.FOLLOW[q["cat"]][q["pattern"]] for q in T_f], dev)
        t1_ = rm.pct([an.mentions(a, q["words"]) for a, q in zip([a for a, _ in rm.say(st_, vocab, dev, g)], T_f)])
        print(f"  {tag:34s}: M2={m2:5.1f}%  new_subj={ns_:5.1f}%  T1={t1_:5.1f}%", flush=True)
    net.log_eng_k.data.copy_(orig_eng_k)
    net.log_sp_k.data.copy_(orig_sp_k)


if __name__ == "__main__":
    main()
