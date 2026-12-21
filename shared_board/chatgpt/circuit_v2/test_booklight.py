import unittest
from booklight_cases import additional
from booklight_run import examine,SEAL,MODES


class TestReading(unittest.TestCase):
    def test_split(self):
        cases,signature=additional()
        self.assertEqual(len(cases),12)
        self.assertEqual(signature,SEAL)
        self.assertEqual(len(MODES),10)
        self.assertEqual(len(set(MODES.values())),10)
        for r in cases:
            self.assertEqual(r["own"].replace(r["a"],r["r"]),r["altered"])

    def test_spelling(self):
        full=[91,57,3]
        levels=dict(spell=2.,gate=.9,finish=.8)
        self.assertTrue(examine(full,levels,full,"file")["success"])
        self.assertFalse(examine(full,levels,full,"line")["success"])
        self.assertTrue(examine(full,dict(levels,finish=.4),full,"line")["success"])
        self.assertFalse(examine(full[:-1],levels,full,"file")["success"])
        self.assertFalse(examine(full,dict(levels,gate=.5),full,"owner")["success"])
        self.assertFalse(examine(full,dict(levels,finish=.5),full,"owner")["success"])
        self.assertTrue(examine(full,dict(levels,spell=0.),full,"usual")["success"])
        self.assertFalse(examine(full,dict(levels,spell=.01),full,"usual")["success"])


if __name__=="__main__":
    unittest.main()
