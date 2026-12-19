"""A repeated assignment changes only the second value and its descendants."""
import unittest
import penpal
import reprise


class Repetition(unittest.TestCase):
    def test_condition_and_controls(self):
        original=penpal.subjects()
        subjects=reprise.subjects()
        self.assertEqual(len(original),240)
        self.assertEqual(len({x["name"] for x in subjects}),240)
        for before,after in zip(original,subjects,strict=True):
            key,changed=before["name"],before["corrected"]
            self.assertNotEqual(key,changed)
            self.assertEqual(key,after["corrected"])
            for k in ("role","length","name"):
                self.assertEqual(before[k],after[k])
            one,two,three=before["turns"]
            same,repeat,ask=after["turns"]
            self.assertEqual(one,same)
            self.assertEqual(tuple(x.replace(changed,key) for x in two),repeat)
            self.assertEqual(three[0],ask[0])
            self.assertEqual(three[1].replace(changed,key),ask[1])
            self.assertEqual(ask[1],"Your "+after["role"]+"'s name is "+key+".")
        self.assertEqual(original,penpal.subjects())

    def test_same_question_requires_two_answers(self):
        visits=reprise.subjects()
        for same,different in zip(visits[:120],visits[120:],strict=True):
            x,y=same["turns"][2],different["turns"][2]
            self.assertEqual(x[0],y[0])
            self.assertNotEqual(x[1],y[1])
