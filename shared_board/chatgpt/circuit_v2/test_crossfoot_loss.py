import math
import unittest
import crossfoot_loss as loss


def batch():
    # Both situation pairs are deliberately nonadjacent in the batch. The first
    # distinguishes a short number from a longer number sharing its first piece.
    a, b = [9, 3], [9, 18, 3]
    c, d = [10, 3], [21, 14, 3]
    x, y = [], []
    for i, (left, right) in enumerate([(a, b), (c, d), (b, a), (d, c)]):
        for j in range(8):
            tokens = left if j == 4 else right if j == 5 else [8, 3]
            x.extend([8*i+j] * len(tokens))
            y.extend(tokens)
    events = [dict(twin=t) for t in [2, 3, 0, 1]]
    return events, x, y


class LossTest(unittest.TestCase):
    def test_stop_is_a_real_candidate(self):
        a, b = loss.plan(*batch())
        self.assertEqual([i[1:] for i in a], [(3, 18), (18, 3), (18, 3), (3, 18)])
        self.assertEqual([i[1:] for i in b], [(10, 21), (21, 10), (21, 10), (10, 21)])

    def test_misaligned_account_rejected(self):
        events, branches, labels = batch()
        events[0]["twin"] = 3
        with self.assertRaises(ValueError):
            loss.plan(events, branches, labels)
        events, branches, labels = batch()
        labels[branches.index(4)] = 20
        with self.assertRaises(ValueError):
            loss.plan(events, branches, labels)
        events, branches, labels = batch()
        labels[branches.index(4)+1] = 99
        with self.assertRaises(ValueError):
            loss.plan(events, branches, labels)

    def test_joint_removes_additive_logit_preferences(self):
        events, branches, labels = batch()
        scores = [[0.] * 32 for _ in labels]
        positions = loss.plan(events, branches, labels)
        self.assertAlmostEqual(loss.check_value(scores, positions, "focus"), loss.WEIGHT * math.log(32))
        for four in positions:
            token = four[0][1]
            for i, (row, _, _) in enumerate(four):
                scores[row][token] = 3 + 7*(i // 2) - 5*(i % 2)
        baseline = loss.WEIGHT * math.log(2)
        self.assertAlmostEqual(loss.check_value(scores, positions, "joint"), baseline)
        self.assertGreater(loss.check_value(scores, positions, "local"), baseline)
        for four in positions:
            for row, good, other in four:
                scores[row][good] += 1
        self.assertLess(loss.check_value(scores, positions, "joint"), baseline)

    def test_partial_shortcut_can_fool_joint(self):
        e, x, y = batch()
        z = [[0.] * 32 for _ in y]
        positions = loss.plan(e, x, y)
        for four in positions:
            for i, (row, good, _) in enumerate(four):
                z[row][good] = 100 if i == 0 else -2
        self.assertLess(loss.check_value(z, positions, "joint"), 1.e-8)
        self.assertGreater(loss.check_value(z, positions, "local"), .1)

    def test_stable_extremes_and_inactive_positions(self):
        e, x, y = batch()
        positions = loss.plan(e, x, y)
        scores = [[-1000.] * 32 for _ in y]
        for i, r in enumerate(scores):
            r[8] = 1000.
        for arm in loss.ARMS:
            value = loss.check_value(scores, positions, arm)
            self.assertTrue(math.isfinite(value))
            scores[0][14] += 4000
            self.assertEqual(value, loss.check_value(scores, positions, arm))


def check_tensors():
    """Optional independent CPU test. No model import, training or checkpoint."""
    import torch
    torch.set_num_threads(1)
    e, x, y = batch()
    positions = loss.plan(e, x, y)
    active = {v[0] for group in positions for v in group}
    for arm in loss.ARMS:
        scores = torch.linspace(-.75, .75, len(x)*32).reshape(len(x), 32).requires_grad_()
        before = scores.detach().clone()
        result = loss.contrast(scores, torch.tensor(x), torch.tensor(y), e, arm)
        result.backward()
        rows = scores.tolist()
        assert abs(result.item() - loss.check_value(rows, positions, arm)) < 1.e-6
        assert torch.equal(before, scores) and torch.isfinite(scores.grad).all()
        assert {j for j, v in enumerate(scores.grad.abs().sum(1)) if v > 0} == active
        error = 0.
        for group in positions:
            for r, k, t in group:
                for j in (k, t, 8):
                    eps = .0001
                    old = rows[r][j]
                    rows[r][j] = old + eps
                    hi = loss.check_value(rows, positions, arm)
                    rows[r][j] = old - eps
                    lo = loss.check_value(rows, positions, arm)
                    rows[r][j] = old
                    error = max(error, abs((hi-lo)/(2*eps) - scores.grad[r, j].item()))
        assert error < 1.e-6
        print(arm, "gradient error", error)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--tensors"]:
        check_tensors()
    else:
        unittest.main()
