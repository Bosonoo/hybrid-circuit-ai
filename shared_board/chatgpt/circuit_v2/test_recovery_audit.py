"""Integrity checks on synthetic copies of published rows. No files are edited."""
import unittest

import recovery_audit as audit


def changed(name, mutate):
    def load(key):
        rows = audit.table(key)
        if key == name:
            mutate(rows)
        return rows
    return load


class RecoveryAudit(unittest.TestCase):
    def test_historical_groups(self):
        self.assertEqual(audit.verify("CROSSORDER", audit.crossorder())[:2], (22, 140036))
        self.assertEqual(audit.verify("AUTHORSHIP", audit.authorship())[:2], (6, 47728))
        self.assertEqual(audit.verify("TURNKEY", audit.turnkey())[:2], (6, 8488))

    def test_missing_screen_batch(self):
        with self.assertRaisesRegex(ValueError, "TURNKEY batch count"):
            list(audit.turnkey(changed("turnkey_batches", lambda rows: rows.pop())))

    def test_wrong_synthetic_screen(self):
        def swap(rows):
            a, b = rows[:2]
            a["frame_sha256"], b["frame_sha256"] = b["frame_sha256"], a["frame_sha256"]

        with self.assertRaisesRegex(ValueError, "TURNKEY original record"):
            list(audit.turnkey(changed("turnkey_batches", swap)))

    def test_inconsistent_deck(self):
        def rewrite(rows):
            rows[-1]["deck_sha256"] = "0" * 64

        with self.assertRaisesRegex(ValueError, "TURNKEY shared deck"):
            list(audit.turnkey(changed("turnkey_batches", rewrite)))

    def test_missing_row(self):
        def remove(rows):
            rows.remove(audit.single(rows, writer=audit.WRITER, course="front",
                                     seed="1", phase="fit", step="62"))

        with self.assertRaisesRegex(ValueError, "step sequence"):
            list(audit.crossorder(changed("crossorder_steps", remove)))

    def test_changed_gradient(self):
        def edit(rows):
            g = audit.select(rows, writer=audit.WRITER, seed="1", course="either", phase="pre")[0]
            g["norm"] = str(1 + float(g["norm"]))

        with self.assertRaisesRegex(ValueError, "training log"):
            list(audit.crossorder(changed("crossorder_gradients", edit)))

    def test_wrong_seed(self):
        def swap(rows):
            group = dict(arm=audit.WRITER, version="writer", phase="fit", step="128", attempt="1")
            a, b = [audit.single(rows, seed=seed, **group) for seed in ("1", "2")]
            a["seed"], b["seed"] = b["seed"], a["seed"]

        with self.assertRaisesRegex(ValueError, "AUTHORSHIP log"):
            list(audit.authorship(changed("authorship_steps", swap)))

    def test_identical_data_different_newlines(self):
        rows = list(audit.crossorder())
        rows[0] = rows[0].replace(b"\r\n", b"\n")
        with self.assertRaisesRegex(ValueError, "digest collection"):
            audit.verify("CROSSORDER", rows)

    def test_substituting_a_duplicate_fails(self):
        rows = list(audit.authorship())
        rows[0] = rows[-1]
        with self.assertRaisesRegex(ValueError, "digest collection"):
            audit.verify("AUTHORSHIP", rows)


if __name__ == "__main__":
    unittest.main()
