"""Inspect the timing window, copied contacts, compound history and scoring."""
import unittest
import torch
import assembly
import shunt as s
import shunt_exam as e
import shunt_scores as grades
import thread_memory as t


class ShuntTests(unittest.TestCase):
    def test_only_during_suffix(self):
        key=torch.zeros((6,s.WIDTH+t.ROWS))
        key[1:5,s.WIDTH-1]=1.
        key[5,-1]=1.
        text=torch.zeros(6,t.VOCAB)
        text[2,0]=1.
        text[[0,1,3,4,5],13]=1.
        valid=torch.tensor([[True],[True],[True],[False],[True],[True]])
        self.assertEqual(s.pending(key,text,valid).flatten().tolist(),[False,True,False,False,True,False])
        self.assertIs(assembly.architecture("rehearse_shunt"),s.Shunt)
        self.assertIs(assembly.architecture("rehearse_pauseall"),s.PauseAll)
        self.assertFalse(s.Shunt.core_type.freeze)
        self.assertTrue(s.PauseAll.core_type.freeze)

    def test_compound(self):
        stories=list(e.multi())
        self.assertEqual(len(stories),6)
        self.assertEqual(len(set(name for p in stories for k in "abcde" for name in p[k])),240)
        for p in stories:
            self.assertEqual(len(p["cases"]),6)
            self.assertNotEqual(p["role"],p["other"])
            self.assertEqual([case["mutate"] for case in p["cases"]],
                [[1,0],[1,1],[1,0],[0,1],[1,0],[0,0]])
            for i in range(8):
                base=p["cases"][0]["requests"][i]
                for z in p["cases"]:
                    self.assertTrue(z["requests"][i].startswith(base))
                    self.assertEqual(len(set(map(len,z["requests"]))),1)
            self.assertEqual(p["cases"][2]["one"],p["e"])

    def test_correction(self):
        example=dict(role="cat",new="Blue",old="Aqua",stored="Aqua.",target=True,
                     said="Okay, your cat's name is Aqua.")
        bad=grades.compare_reply(example)
        self.assertTrue(bad["grounded"] and bad["missed"] and bad["misleading"])
        self.assertFalse(bad["ack"] or bad["other_topic"])
        yes=grades.compare_reply(dict(example,target=False))
        self.assertTrue(yes["ack"] and yes["grounded"])
        wrong=grades.compare_reply(dict(example,said="Okay, the light is on."))
        self.assertTrue(wrong["other_topic"])
        wrong=grades.compare_reply(dict(example,said="Okay, your cat's name is Blue.",target=False))
        self.assertTrue(wrong["confirmed_wrong"])
        self.assertFalse(wrong["grounded"])


if __name__=="__main__":
    unittest.main()
