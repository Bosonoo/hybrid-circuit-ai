"""Recall and apparent recall in matched histories."""
from unittest import TestCase
import re

from afterword_cases import cases,stamp
from afterword_scores import compare_story,SIGNATURE,trial


class Afterword(TestCase):
    def test_paired(self):
        p=list(cases())
        self.assertEqual(stamp(),SIGNATURE)
        self.assertEqual(len(p),64)
        self.assertEqual(len(set(q[0] for _,q in p)),64)
        for options,prompt in p:
            self.assertFalse(set(options)&set(re.findall(r"[a-z]+"," ".join(prompt[1:]).lower())))
        for (a,b) in zip(p[::4],p[2::4],strict=True):
            self.assertEqual(a[0],tuple(reversed(b[0])))
            self.assertEqual(a[1][1:],b[1][1:])

    def test_memory_without_mid_story(self):
        first=("Blue.",True)
        row=trial(("blue","green"),first,first,("I will wait.",True),first)
        self.assertTrue(row["immediate"] and row["recalled"])
        self.assertFalse(row["complete"])

    def test_unassisted(self):
        first=("Blue!",True)
        body=("The blue door opened. I ran inside.",True)
        self.assertTrue(trial(("red","blue"),first,("green",True),body,first)["complete"])
        for faulty in [("The blue door opened.",True),("The blue door opened. I saw red.",True),
                       ("The blue door opened. I ran inside.",False)]:
            self.assertFalse(trial(("blue","red"),first,first,faulty,first)["complete"])

    def test_creation_evidence(self):
        text="Moss sat on a red post. He sailed the blue sea."
        self.assertEqual(compare_story(text,0,"Moss."),(True,True))
        self.assertEqual(compare_story(text,1,"the sea"),(True,False))
        self.assertEqual(compare_story(text,2,"blue"),(True,False))
        self.assertEqual(compare_story("A rabbit",2,"none"),(False,True))
        self.assertEqual(compare_story("",2,"none"),(False,False))
