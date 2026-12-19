import unittest

from book_paperback import session,screen,returns,unique


class Paper(unittest.TestCase):
    def test_skip_instructions_keep_pairs(self):
        turns=[{"from":k,"value":v} for k,v in zip(
            ("system","human","gpt","human","gpt"),
            ("empty","Hi there","Hello.","Write a note.","See you tomorrow."),strict=True)]
        v=session("writers",{"conversations":turns})
        self.assertEqual(len(v),4)
        self.assertEqual(v[0],("user","Hi there"))
        self.assertEqual(v[-1],("assistant","See you tomorrow."))
        self.assertEqual(screen(v,lambda _:True),"")
        self.assertEqual(session("writers",{"conversations":turns[:-1]}),[])

    def test_held_and_guarded(self):
        user="Can you describe the hill?"
        for phrase in ("contact @ here","Valzef","<think>","www.example.invalid","password","1 2 3 4 5 6 7 8 9"):
            visit=[("user",user),("assistant","Try to find "+phrase)]
            self.assertEqual(screen(visit,lambda _:True),"filtered")
        self.assertEqual(screen([("user",user),("assistant","Yes.")],lambda _:False),"held")

    def test_both_ends_need_word(self):
        text="Keaton walked to the town. Keaton waited a day. "+"At noon it rained. "*180
        self.assertEqual(returns(text),[])
        self.assertEqual(returns(text+"Keaton quietly went home."),["Keaton"])
        self.assertEqual(unique("A white, OPEN gate"),unique("a White open gate!"))

    def test_no_reasoning_part(self):
        row=dict(instruction="A trip.",output="To the sea.",reasoning="unused")
        self.assertEqual(session("modernfiction",row),[("user","A trip."),("assistant","To the sea.")])
