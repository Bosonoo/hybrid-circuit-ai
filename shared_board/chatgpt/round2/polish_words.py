"""Grammar variety. No class labels sent to the model."""
import numpy as np
from lessons import words
from project_words import SET,CHANGE,IF,ASK,GO,Requests


def forms():
    rng = np.random.default_rng(990123)
    pick = lambda options:str(rng.choice(options))
    def article(k="a"):
        return pick(["a ","a ","a ","the "])+"{"+k+"}"
    def verb():
        return pick(["add","include","use","put in","give me","have","put in the picture"])
    def statement():
        start = pick(["Let's ","I want you to ","Could you ","Can we ","Please ","","Please also "])
        v = pick([start+verb()+" "+article(),
                  pick(["We need ","We should have ","I'd like ","I want ","Let's have ",
                        "There needs to be ","I also want ","My picture needs ","There should be "])+article(),
                  article()+pick([" in there"," for our picture"," will do"," in my picture"," as well"])])
        return v+pick(["",""," in our picture"," too"," for me"," in it"," here"," in there"])
    def update():
        return pick(["No, ","On second thought, ","Actually, ","Sorry, ","Please ","Instead, "])+pick(
            ["I want ","put in ","use ","make it ","switch to ","I prefer ","I'd choose "])+article()+pick(
            [""," now"," instead"," this time"])
    def conditional():
        start = pick(["if ","if ","if ","only if "])
        when = pick(["there is ","there's ","we have ","we chose ","we included ","we planned ",
                     "you chose ","our picture includes ","it has ","you have ","we put in ",
                     "you want ","you put in ","you plan ","I chose ","the picture has "])
        end = pick([""," instead"," now"," for me"," for this picture"])
        v = pick([verb(),"change that to","switch to","make that","make it","change it to"])
        return start+when+article()+pick([", ",", please "," then ",", then "])+v+" "+article("b")+end
    def ask():
        detail = pick(["what we will draw","our plan","the plan","what we chose","what we planned",
                       "which things we chose","the three things","what is in the picture","what you will draw",
                       "what's in our picture","about our picture","the things you will draw"])
        q = pick(["what","which things","which three things","what things"])
        item = pick(["it","the picture","our picture","the plan","our plan","the drawing"])
        return pick([pick(["tell me ","can you tell me ","please tell me ","remind me ","say "])+detail,
                     q+pick([" are in "," will be in "," was in "," is in "," did we want in "])+item,
                     q+pick([" are you going to "," will you "," did we choose to "," are we going to ",
                             " are you planning to "," should we "," will we "])+pick(["paint","sketch","draw"]),
                     "what"+pick(["'s"," is"])+" "+item])
    def go():
        return pick(["","could you ","please ","go ahead and ","now ","please go ahead and ",
                     "can you ","will you ","I want you to "])+pick(["draw","paint","sketch","make"])+pick(
                         [" it"," it"," this"," our picture"," the picture"," that"," our drawing",
                          " what we planned"," what we picked"," the drawing"," what we chose"])
    out = []
    for i,(fn,base) in enumerate(zip((statement,update,conditional,ask,go),(SET,CHANGE,IF,ASK,GO))):
        seen,lines = set(base),[]
        count = 128 if i==2 else 240
        while len(lines)<count:
            text = fn()+pick(["",""," please"," now"," for me"," today"," again",""])+pick(
                ["?",".","?","?"] if i==3 else [".",".",".","!","?",""])
            text = text[0].upper()+text[1:]
            if text not in seen and len(words(text.format(a="house",b="tree")))<=16:
                seen.add(text)
                lines.append(text)
        out.append(tuple(base)*(count//(2*len(base)))+tuple(lines))
    return tuple(out)


def make(c):
    return Requests(c,forms())
