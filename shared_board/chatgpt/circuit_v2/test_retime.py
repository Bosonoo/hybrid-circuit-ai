"""RETIME controls. The archival checks and deck tests require no model or device."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retime_counts as counts
import retime_speech as speech


class RecordTests(unittest.TestCase):
    def test_plan(self):
        text = Path(__file__).with_name("RETIME.md").read_text(encoding="utf-8")
        stage_a = text.split("## Stage A • sensitivity", 1)[0].rstrip() + "\n"
        self.assertEqual(sha256(stage_a.encode()).hexdigest(), counts.PLAN)

    def test_missing_and_matched(self):
        f = counts.cases
        for panel, depth in f.SHAPE:
            deck = f.tables(panel, depth)
            matches = [speech.absent(panel, row) for row in deck]
            self.assertEqual([sum(slot == k for slot, _ in matches) for k in range(4)], [12]*4)
            # An added occurrence of the unknown subject must invalidate the contrast.
            row = list(deck[0])
            row[4] = (*row[4], row[7])
            with self.assertRaises(AssertionError):
                speech.absent(panel, row)

    def test_tamper(self):
        # Exercise receipt validation with bytes in memory.
        proof = {"sample": 1}
        run = {"exam": counts.cases.pin(proof), "exam_ms": 1200}
        raw = json.dumps(dict(proof=proof, seconds=1.2, stamp=run["exam"]),
                         sort_keys=True, separators=(",", ":")).encode()
        with patch.object(counts, "local_file") as located:
            f = located.return_value
            f.stat.return_value.st_size = len(raw)
            f.read_bytes.return_value = raw
            self.assertEqual(counts.proof(None, 1, "exam", run), run["exam"])
            f.read_bytes.return_value = raw.replace(b'"sample":1', b'"sample":0')
            with self.assertRaises(AssertionError):
                counts.proof(None, 1, "exam", run)

    def test_public_evidence(self):
        data = counts.load()
        tally = counts.recount(data)
        self.assertEqual(tally, counts.recount(data, True))
        self.assertEqual(counts.cases.pin(tally),
                         "794e3a798f60e605b52901e8f88a6be509cfd57f37f8dd2942a8054d6f719de4")
        visits = speech.speech_data(None)
        checks = dict(absent=speech.missing(data[0]), speech=speech.align(data, visits),
                      branches=speech.matched_branches(data, visits))
        self.assertEqual(checks["absent"], speech.missing(data[0], True))
        self.assertEqual(checks["speech"], speech.align(data, visits, True))
        self.assertEqual(counts.cases.pin(checks),
                         "d21c08c0483b21519417b0980f4c201e2df70c62c16afcb0273df16f307a3aff")
        for name, rows in {**tally, **checks}.items():
            saved = counts.METRICS / ("retime_" + name + "_001.csv")
            self.assertEqual(saved.read_bytes().replace(b"\r\n", b"\n"), counts.render(rows))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    unittest.main()
