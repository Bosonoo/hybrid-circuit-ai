import unittest
import draftmark_scores as d

ITEM={"name":"Olera","obj":"compass","alt":"violin"}


def given(line):
    return d.measure(line,ITEM,"Rayfen")


class Mark(unittest.TestCase):
    def test_letters(self):
        self.assertTrue(all(d.one("olera",v) for v in ("oleara","oler","olara")))
        self.assertFalse(any(d.one("olera",v) for v in ("olear","ol","olera","olearaaa")))
        r=given("Olera's compass. Olera. Olara, olara, Blera.")
        self.assertEqual((1,2,1,1,1,1),(r["bare"],r["exact"],r["forms"],r["near"],r["altered"],r["asked"]))

    def test_negative(self):
        r=given("Rayfen's Rayfin. Oleran. Olara's. Oleran.")
        self.assertEqual((1,1,1,3,2,0),(r["control_exact"],r["control_altered"],r["near_only"],
                                            r["near"],r["forms"],r["altered"]))
        self.assertEqual(given("")["last"],0)

    def test_boundaries(self):
        def reply(n,other):
            return given("word "*99+"Olera "+"word "*n+"Olera compass "+other+"word "*300)
        self.assertEqual(reply(799,"")["bracket"],0)
        self.assertEqual(reply(800,"")["full"],1)
        self.assertEqual(reply(800,"violin ")["full"],0)
        self.assertEqual(d.together(reply(800,""),reply(800,"violin "))["both_name"],1)
        self.assertEqual(d.together(reply(800,""),reply(800,"violin "))["both_full"],0)

    def test_origin(self):
        self.assertEqual(d.where("original","xlong"),"v2orchardoriginal")
        self.assertEqual(d.where("original","long"),"v2spindleafter")


if __name__=="__main__":
    unittest.main()
