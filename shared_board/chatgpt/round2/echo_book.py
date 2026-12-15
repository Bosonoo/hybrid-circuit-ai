"""R1R. Broader practice, still no label inside the model."""
from reply_book import Words,FAMILIAR,Demonstrations,check_words
from lessons import words

EXTRA = Words(
    ("Pick a colour that you want.","Which colour is your pick?","Please choose a colour.",
     "Could you choose your own colour?","Make a choice of colour.","What colour would you like?",
     "What is your own choice of colour?","You decide on a colour.","Pick the colour you like."),
    ("I would like {v}.","Take {v} for me.","My own pick is {v}.","I choose the colour {v}.",
     "For my colour I pick {v}.","The one I pick is {v}.","My colour will be {v}."),
    ("I named my dog {v}.","Let me introduce my dog {v}.","I have a dog called {v}.",
     "I gave my dog the name {v}.","You can call my dog {v}.","The dog's name is {v}."),
    ("My choice has changed to {v}.","I want {v} instead.","Let me pick {v} instead.",
     "My pick should be {v}.","Can I change mine to {v}?","I will go with {v} now.",
     "I made a mistake. It should be {v}.","I mean {v} for my choice."),
    ("Can you tell me what my dog is called?","Do you know my dog's name?",
     "What is the name of my dog?","What did I call my dog?","Please name my dog."),
    ("Which one did you pick?","What was your pick?","Can you tell me what you chose?",
     "Please tell me your choice.","What colour was your choice?","What was your own pick?",
     "Do you remember the colour that you picked?","Tell me the colour you picked."),
    ("Which one did I pick?","What was my pick?","Can you tell me what I chose?",
     "Please tell me my choice.","What colour was my choice?","What was my own pick?",
     "Do you remember the colour that I picked?","Tell me the colour I picked."),
    ("Now show your choice.","Can you point to your colour?","Move the hand to your choice.",
     "Find the colour you picked.","Go over to your pick.","Show the one you chose.",
     "Please point at your choice.","You can reach for your colour."))


def lesson():
    def expand(basic,extra):
        seq = basic+extra
        def introduce(fragment,s):
            keep = fragment.endswith(". ") or s.startswith(("I ","I'"))
            return fragment+(s if keep else s[0].lower()+s[1:])
        return tuple(dict.fromkeys(seq+tuple(introduce(p,s) for p in (
            "All right, ","One more thing. ","So, ","And now, ","Just to be clear, ")
            for s in seq if len(words(introduce(p,s)))<=16)))
    result = Words(*(expand(a,b) for a,b in zip(FAMILIAR,EXTRA)))
    check_words(result)
    return result


class Practice(Demonstrations):
    def __init__(self,d,c):
        super().__init__(d,c,lesson(),True)
