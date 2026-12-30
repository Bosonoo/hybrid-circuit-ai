"""Small synthetic checks. No Torch import, earlier exam calls or checkpoint access."""
from pathlib import Path
from collections import Counter
from itertools import islice
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).absolute().parent))
import tutorbench_cases as c
import tutorbench_teacher as tutor
import tutorbench_teach as teach
import tutorbench_train as train
import tutorbench_score as score


class Study(unittest.TestCase):
    def test_partitions(self):
        assert len(set(c.STUDY+c.FRESH)) == 8
        training, development, practice, test = [c.deck(s) for s in ("teacher", "audit", "practice", "transfer")]
        assert len(set(q.prompt() for q in practice + test)) == 64
        assert all(t.prompt() not in {q.prompt() for q in practice + training + development} for t in test)
        for split in (practice, test):
            assert Counter(q.kind for q in split) == dict(trade=8, corrected=8, imagined=8, role=4,
                                                        colour=2, missing=2)
            for q in split:
                assert q.target() and q.matches(q.target())
                assert q.compatible(q.fixed()) and not q.compatible(q.target())
                for line in (q.prompt(), q.question(True), c.retry(q, q.fixed()), c.QUIET):
                    assert 0 < len(re.findall("[A-Za-z]+", line)) <= 52

    def test_inventory(self):
        for split in ("practice", "transfer"):
            cases = c.deck(split)
            for i in range(0, 28, 2):
                a, b = cases[i:i+2]
                assert (a.n, a.k, a.word, a.who) == (b.n, b.k, b.word, b.who)
                if i < 24:
                    assert a.question() == b.question()
                    delta = 0 if a.kind == "imagined" else a.k
                    assert [int(q.target()) for q in (a, b)] == [a.n-delta, a.n+delta]
                    if a.kind == "corrected":
                        assert all(q.account().split("Correction. ")[1] == q.move(q.reverse) for q in (a, b))
                else:
                    assert a.account() == b.account()
                    assert [a.target(), b.target()] == [a.who, a.other]
            assert cases[31].matches("What colour is it?")
            assert not cases[31].matches("What colour is it")
            assert not cases[31].matches("I don't know.")
            assert not cases[29].matches("Blue.")

    def test_targets_and_isolation(self):
        text = tutor.Text(tutor.alphabet())
        assert len(set(text.vocab)) == len(text.vocab)
        for q, a, hint in c.audit():
            assert q.compatible(hint)
            assert not re.search(r"[0-9]", hint)
            assert not q.matches(hint)
            x, y = text.example(q.prompt(), a, hint)
            pre = text.prefix(q.prompt(), a)
            assert x[:len(pre)] == pre and len(x) == len(y) <= tutor.LENGTH
            assert all(label == -100 for label in y[:len(pre)-1])
            assert y[-1] == tutor.EOS and y[len(pre)-1:-1] == x[len(pre):]
            assert text.decode(y[len(pre)-1:-1]) == hint
        train = list(islice(c.lesson_stream(), 500))
        again = list(islice(c.lesson_stream(), 500))
        assert train == again
        assert not {q.prompt() for q in c.deck("transfer")} & {q for q, _, _ in train}
        assert text.prefix("I gave 2.", "3") != text.prefix("I gave 2.", "4")

    def test_guarded_grading(self):
        ok = dict(text="Garden.", ended=True, bad=0, ids=[8,3], attempt=[8,3])
        assert c.prior_ok("route", "garden", ok)
        assert not c.prior_ok("route", "garden", dict(ok, bad=1))
        assert not c.prior_ok("route", "garden", dict(ok, ended=False))
        assert not c.prior_ok("quiet", "", ok)
        assert not c.prior_ok("story", ("garden","river"), ok)

    def test_supervision(self):
        class FakeLexicon:
            legal = [True]*512
            @staticmethod
            def ids(s):
                return [ord(char)+8 for char in s]
            @staticmethod
            def decode(ids):
                return "".join(chr(x-8) for x in ids if x >= 8)
        lex = FakeLexicon()
        for tape in ((97, 98, 3), (3,), tuple([97]*16)):
            tokens, y, slots = teach.pack((("Try", tape, False), ("Again", "3", True)), lex)
            assert [target for target in y if target > 0] == [*lex.ids("3"), 3]
            assert all(slot == 1 for target, slot in zip(y, slots) if target > 0)
            assert all(y[i] == 0 for i, t in enumerate(tokens) if i < tokens.index(1,2)
                       and (t == 2 or (t >= 8 and i > tokens.index(2))))
        # Verify that the evidence and cost of supervision are identical across
        # arms even with a wrong first response or a silence.
        practice = {"rows":[]}
        for q in c.deck("practice"):
            guesses = [9, 3] if q.reverse else [3]
            branches = {a:dict(hint=(q.fixed() if a == "live" else c.NEUTRAL),
                               retry=dict(attempt=guesses)) for a in c.ARMS}
            practice["rows"].append(dict(j=q.j, first=dict(ids=guesses, attempt=guesses, ended=True),
                                          branches=branches, fresh="must be absent"))
        course = train.course(practice)
        assert "fresh" not in str(course)
        assert sorted(k for batch in teach.order() for k in batch) == list(range(32))
        for j in range(8):
            labels = [tuple(x[-1][1] for x in teach.lessons(j, a, course)) for a in c.ARMS]
            assert len(set(labels)) == 1
        assert len(set(teach.ANCHORS)) == 8
        assert set(teach.ANCHORS).isdisjoint({(x.prompt(), x.target()) for x in c.deck("transfer")})

    def test_rates(self):
        rows = [dict(ids=[8,3], attempt=[8,3], text=q.target(), ended=True, bad=0)
                for q in c.deck("practice")]
        full = score.summary(rows, "practice")
        assert full["right"] == 32 and full["opposed"] == 8 and full["same"] == 4
        after = list(rows)
        after[2] = dict(rows[2], bad=1)
        after[8] = dict(rows[8], ended=False)
        assert score.delta(rows, after, "practice")["spoils"] == 2
        assert score.delta(after, rows, "practice")["repairs"] == 2
        assert score.summary(after, "practice")["opposed"] == 6
        assert score.silent(dict(ids=[3], attempt=[3], ended=True))
        assert not score.silent(dict(ids=[3], attempt=[5], ended=True))

    def test_prior_export(self):
        import tutorbench_report as report
        log = [dict(ended=True, bad=0, text="", ids=[3], attempt=[3],
                    query="a"*64, after="b"*64) for _ in c.PRIOR]
        out = report.screen({"parent":dict(prior=log)})
        assert [r["prior_ok"] for r in out] == score.old(log)["bits"]
        assert [r["prior_ok"] for r in out if r["kind"] == "quiet"] == [1, 1]
        assert all("text" not in r and "ids" not in r for r in out)

    def test_secondary_holdout(self):
        import tutorbench_reserve as reserve
        assert len(reserve.seal()) == 64
        for q in reserve.deck():
            assert teach.reference(q) == q.target()
            assert len(re.findall(r"[A-Za-z]+", q.prompt())) <= 52
            assert all(q.prompt() != line for line, _ in teach.ANCHORS)
        assert len(set(c.STUDY + c.FRESH + reserve.PAIRS)) == 12
        # The independent evaluator may load the fitter. No fitter can import
        # the sealed questions or use their results in its updates.
        for script in (train, teach, tutor):
            assert "tutorbench_reserve" not in Path(script.__file__).read_text(encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
