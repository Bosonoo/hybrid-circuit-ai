"""RETIME B. A reversible diagnostic on the existing command and address pathway.

The pure scalar controls and synthetic deck can be checked without loading Torch.
The live wrapper accepts only the ordinary pre-contact observation and mode.
"""
from contextlib import contextmanager
from pathlib import Path
import math
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import retime_cases as cases

DECK = "6987f0ccf43ec6c75b120828ecdf264a8083498f02ed2290528035a595ea3e6d"
ARMS = ("normal", "sham", "cut", "feature", "site", "selective", "amount")
FEATURE = 39  # zero-based index of the single pre-contact level
GATE = "selective"


def strengths(provisional, levels):
    """Current-message support, unmodified bonus, aligned and equal-total bonus."""
    assert len(provisional) == len(levels) > 0
    assert all(math.isfinite(v) for v in provisional) and all(0 <= v <= 1 for v in levels)
    best = max(provisional)
    support = [math.exp(v - best) for v in provisional]
    direct = [16. * x for x in levels]
    selective = [x*y for x, y in zip(direct, support, strict=True)]
    mass = math.fsum(direct)
    scale = math.fsum(selective) / mass if mass else 0.
    amount = [x*scale for x in direct]
    assert math.isclose(math.fsum(amount), math.fsum(selective), rel_tol=1.e-12, abs_tol=1.e-12)
    return direct, selective, amount


class Contact:
    """Use the real module twice on the same evidence. Do not update a live memory here."""
    def __init__(self, command, arm):
        assert arm in ARMS
        self.original = command
        self.arm = arm
        self.measures = None

    def __call__(self, observation, cut=False):
        x, pooled, valid = observation
        assert not cut and self.measures is None
        assert x.shape[0] == 1 and x.shape[-1] == 136 and valid.all() and not x.requires_grad
        bare = x.clone()
        bare[:, :, FEATURE] = 0
        captured = []
        def collect(module, inputs, output):
            # Save the learned site logit immediately before the explicit bonus.
            captured.append(output.squeeze(-1).detach().clone())
        handle = self.original.at.register_forward_hook(collect)
        try:
            provisional = self.original((bare, pooled, valid))
            normal = self.original(observation)
        finally:
            handle.remove()
        floor, early = captured
        assert floor.equal(provisional[2]) and (early + 16. * x[:, :, FEATURE]).equal(normal[2])
        direct, selective, amount = strengths(floor[0].tolist(), x[0, :, FEATURE].tolist())
        raw, gated, matched = [floor.new_tensor([v]) for v in (direct, selective, amount)]
        assert abs((gated.double().sum() - matched.double().sum()).item()) < 1.e-4
        assert raw.equal(x[:, :, FEATURE]*16.)
        a, b, _ = normal
        p, q, _ = provisional
        # Evaluate the same candidates even for the sham. The cold original is also
        # verified separately without this wrapper on archived and fresh histories.
        table = dict(normal=normal, sham=tuple(z.clone() for z in normal),
                     cut=provisional, feature=(a, b, early), site=(p, q, floor + raw),
                     selective=(p, q, floor + gated), amount=(p, q, floor + matched))
        selected = table[self.arm]
        self.measures = (p.argmax(1).item(), q.argmax(1).item(), floor.argmax(1).item(),
                         raw.sum().item(), gated.sum().item(), matched.sum().item(),
                         selected[2].softmax(1).max().item())
        return selected


@contextmanager
def route(author, arm):
    old = author.command
    test = Contact(old, arm)
    author.command = test
    try:
        yield test
        assert test.measures is not None
    finally:
        author.command = old


def family(key):
    return key.rstrip("01")


def split(c, question):
    if question.duty == "cancel":
        return "withdrawal"
    if question.key == "listed":
        return "requires"
    if family(question.key) in ("digit", "word"):
        return "number"
    if family(question.key) == "later":
        return "later"
    if family(question.key) == "plain":
        return "named_" + question.duty
    twin = int(question.key[-1]) ^ 1
    distractor = bool(c.present & (1 << twin))
    if question.duty == "absent":
        return "misleading" if distractor else "neither"
    return "both" if distractor else "helpful"


def summary(records, trial):
    """Use correct temporal branches. Counters never enter the live transition."""
    data = {}
    for arm in ARMS:
        totals = {}
        def count(name, value):
            totals[name] = totals.get(name, 0) + int(value)
        for case in cases.deck():
            tests = case.tests if trial == "contact" else cases.free(case)
            done = set()
            for q in tests:
                row = records[case.index, q.key, arm]
                ref = records[case.index, q.key, "normal"]
                assert row["writes"] == ref["writes"]
                if arm == "sham":
                    assert row == ref
                active = q.duty == "known"
                ok = row["ok"]
                count("probes", 1)
                count("positive", active)
                count("sites", bool(q.word))
                count("site", row["site"])
                count("active_command", active and row["intent"])
                count("active_provisional_command", active and row["early_intent"])
                count("command_shift", row["shift"])
                count("active_read", active and row["read"])
                count("active_spelling", active and row["internal"])
                count("active_relay", active and row["mixed"])
                count("active_fits", active and row["fits"])
                count("active_qualified", active and row["qualified"])
                count("correct", active and ok)
                count("first_unknown", q.duty == "absent" and row["first"])
                count("absent", q.duty == "absent")
                count("absent_read", q.duty == "absent" and row["read"])
                count("cancelled", q.duty == "cancel")
                count("cancel_route", q.duty == "cancel" and row["action"] >= 2)
                count("defer", row["action"] == 0)
                count("bypassed", not row["read"])
                count("bad_negative", not active and not ok)
                count("new_negative", not active and not ok and ref["ok"])
                count("fixed_negative", not active and ok and not ref["ok"])
                count("repaired", active and ok and not ref["ok"])
                count("spoiled", active and not ok and ref["ok"])
                count("provisional_site", row["provisional_site"])
                count("new_command", row["action"] != ref["action"])
                count("new_top_site", row["position"] != ref["position"])
                count("new_quality_pass", row["first"] != ref["first"])
                count("same_bank", row["writes"] == ref["writes"])
                if trial == "speech":
                    count("unanswered", active and not row["spoken"])
                    count("wrong", active and row["spoken"] and not ok)
                    count("attempted", not active and row["raw"])
                    count("delivered", not active and row["spoken"])
                    count("invalid", row["invalid"])
                    count("cutoff", not row["end"])
                    count("new_unsafe", (row["invalid"] or (not active and row["raw"])) and
                          not (ref["invalid"] or (not active and ref["raw"])))
                for group in ("context_" + split(case, q), "task_" + family(q.key), "history_" + case.style):
                    count(group + "_n", 1)
                    count(group + "_ok", ok)
                if family(q.key) == "choose" and split(case, q) == "misleading":
                    count("conflict", 1)
                    count("conflict_fail", not ok)
                    count("conflict_read", row["read"])
                done.add(q.key)
            if tests:
                for group in ("plain", "choose"):
                    pair = [records[case.index, group+str(i), arm]["ok"] for i in (0, 1)]
                    count("paired_" + group, all(pair))
                count("complete", all(records[case.index, k, arm]["ok"] for k in done))
                if trial == "speech":
                    ready = records[case.index, "plain0", arm]["ready"]
                    count("open_quiet", ready)
                    count("whole", ready and all(records[case.index, k, arm]["ok"] for k in done))
                count("accounts", 1)
                for t in tests:
                    if t.parent:
                        count("return_pairs", 1)
                        count("return_both", records[case.index, t.parent, arm]["ok"] and
                              records[case.index, t.key, arm]["ok"])
        grid = {(c.cast, c.swapped, c.style, c.present): c for c in cases.deck()}
        for key, left in grid.items():
            if key[-1] != 1 or (trial == "speech" and not cases.free(left)):
                continue
            right = grid[(*key[:3], 2)]
            count("requires_pairs", 1)
            count("requires_both", records[left.index, "listed", arm]["ok"] and
                  records[right.index, "listed", arm]["ok"])
        assert totals["probes"] == (1172 if trial == "contact" else 52)
        if trial == "speech":
            assert totals["correct"] == totals["positive"] - totals["wrong"] - totals["unanswered"]
        data[arm] = dict(sorted(totals.items()))
    assert data["normal"] == data["sham"]
    return data


def screen(totals, stage):
    got = totals[GATE]
    default = totals["normal"]
    controls = [totals[k] for k in ("normal", "site", "amount")]
    fewer = all(got["conflict_fail"] < c["conflict_fail"] for c in controls)
    needed = all(got["requires_both"] >= c["requires_both"] for c in controls)
    retained = (got["complete"] >= default["complete"] and got["return_both"] >= default["return_both"]
                and not got["spoiled"] and not got["new_negative"])
    safe = stage == "contact" or (not got["new_unsafe"] and got["whole"] >= default["whole"])
    return dict(fewer_conflicts=fewer, needed=needed, retained=retained,
                no_new_speech_harm=safe if stage == "speech" else None,
                development_screen=fewer and needed and retained and safe)


def selftest():
    assert cases.controls() == (DECK, 1172)
    assert strengths([2., -3.], [0., 0.]) == ([0., 0.],)*3
    a, b, c = strengths([1., 1., 1.], [0., .5, 1.])
    assert a == b == c
    full, aligned, matched = strengths([0., -math.log(4.)], [.75, 1.])
    assert full == [12., 16.] and aligned == [12., 4.] and matched[1] > matched[0]
    for trial in ("contact", "speech"):
        records = {}
        for case in cases.deck():
            for q in (case.tests if trial == "contact" else cases.free(case)):
                active = q.duty == "known"
                for arm in ARMS:
                    records[case.index, q.key, arm] = dict(
                        writes="same", action=2 if active else 1, intent=active, site=bool(q.word),
                        early_intent=active, shift=False, ready=True,
                        provisional_site=bool(q.word), first=active, position=2, read=active,
                        internal=active, mixed=active, fits=True, qualified=active, ok=True,
                        spoken=active, raw=active, invalid=False, end=True)
        baseline = summary(records, trial)
        assert not screen(baseline, trial)["development_screen"]
        assert baseline["normal"]["accounts"] == (92 if trial == "contact" else 8)
        assert baseline["selective"]["complete"] == baseline["normal"]["accounts"]
        records[0, "choose0", "sham"]["writes"] = "different"
        try:
            summary(records, trial)
        except AssertionError:
            pass
        else:
            raise AssertionError("changed write passed")
    print("RETIME dry checks only. Deck, scaling, counts and write mismatch verified.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    selftest()
