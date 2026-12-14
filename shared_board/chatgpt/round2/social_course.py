"""Q1 practice. Templates belong to the lesson writer, never the runtime."""
from itertools import product
import numpy as np

from lessons import Q,A,ans,words

# The two activities within one set are ordered independently of the
# choice of pet. A follow-up requires both the pet and the activity.
PETS = ("dog","cat")
ACTS = ("draw","play","sing","tell a story")
ASK = ("What should we draw?","What game should we play?","What should we sing?",
       "Who is in our story?")
PLAN = "We can draw, play a game, sing or tell a story."
CODES = ("hello","user","first","second","visitor","together","options",
         "choice","join","other","remember","bye")
FORMS = {
    "hello":("Hi there!","Hello there!","Hi!","Hey!","Hello!","Hey there!",
             "Hi, can we talk?","Hello, can we chat?","Hello, I'd like to talk."),
    "user":("I am {x}.","I'm {x}.","My name is {x}.","Call me {x}.","I'm called {x}.",
            "My name's {x}.","I go by {x}.","You can call me {x}.","People call me {x}.",
            "My friends call me {x}.","Hi, I'm {x}.","I am called {x}."),
    "animal":("My {p} is called {x}.","My {p}'s name is {x}.","I call my {p} {x}.",
              "My {p} goes by {x}.","I named my {p} {x}.","The name of my {p} is {x}.",
              "Let me introduce my {p}, {x}.","I have a {p} named {x}.","{x} is my {p}."),
    "visitor":("My {p} is here.","My {p} is with me.","My {p} came with me.",
               "My {p} is visiting.","My {p} just came in.","My {p} wants to join us.",
               "Today my {p} is here.","I brought my {p}.","I have my {p} here.",
               "My {p} came to say hello.","My {p} just walked in."),
    "together":("Can you greet both of us?","Say hello to us both.","Say hi to us both!",
                "Say hello to the two of us.","Can you say hi to both of us?",
                "Can you greet us together?","Say hi to me and my pet.",
                "Please greet us both by name.","Hello to both of us please!"),
    "options":("What can we do together?","What should we do now?","What are our choices?",
               "What can we do for fun?","Can we do something fun?","Any ideas for a game?",
               "What do you want to do?","What could we all do?","What are the options?"),
    "choice":("Let's {a}.","I'd like to {a}.","I want to {a}.","We could {a}.",
              "I'd like us to {a}.","I'd love to {a}.","I think we should {a}.",
              "Can we {a}?","I would like to {a}.","I choose to {a}.","Let's {a} together.",
              "It would be fun to {a}.","We want to {a}."),
    "join":("Can my pet join in?","Can my pet do that too?","Can my pet join us?",
            "Can my pet take part?","Can my pet be part of it?","Can my pet help?",
            "Can my pet come too?","Can my pet do it with us?","Can my pet join me?"),
    "other":("What about my other pet?","How about the other one?",
             "Can the other one do it too?","And my other pet?","And the other one?",
             "Can my other pet join?","Could the other one do that too?",
             "What about the other one?","Can the other one come too?"),
    "remember":("Which pet was here with me?","Which pet did I bring?",
                "Who was here with me?","Which pet came to visit?",
                "Which pet came with me?","Who came to say hello?",
                "Which pet joined us first?","Who was the first visitor?"),
    "bye":("Bye!","See you later!","Goodbye!","Bye for now!","I'm leaving now.",
           "I have to go.","I need to go now.","Time for me to go.","See you soon!"),
}


def line(d,key):
    """Prompt and reply pairs for each role. Three integers index the three
    literal names in a lesson. No such indices are present in model inputs.
    """
    if key=="hello":
        return key,"Hi! What is your name?",{}
    if key=="user":
        return key,"It's good to meet you, {me}!",dict(x="{me}")
    if key=="together":
        return key,"Hello, {me} and {here}!",{}
    if key=="options":
        return key,PLAN,{}
    if key=="bye":
        return key,"See you later, {me}!",{}
    if key=="join":
        return key,"Yes, {here} can {action} with us!",{}
    if key=="other":
        return key,"{away} can {action} too!",{}
    if key=="remember":
        return key,"Your {present}, {here}.",{}
    if key=="visitor":
        return key,"Hello, {here}!",dict(p="{present}")
    if key=="choice":
        return key,"{ask}",dict(a="{request}")
    if key in ("first","second"):
        return "animal","{reply}",dict(x="{value}",p="{animal}")
    raise KeyError(key)


def lines(d,forms,pet,act,order,picks):
    # Placeholders me, dog and cat survive template expansion until the
    # random proper names are substituted. This is only a text generator.
    out = []
    inc = dict(me="{me}",here="{"+PETS[pet]+"}",away="{"+PETS[1-pet]+"}",
               present=PETS[pet],action=ACTS[act],request="play a game" if act==1 else ACTS[act],
               ask=ASK[act])
    for k,j in zip(CODES,picks):
        g,answer,template = line(d,k)
        if k in ("first","second"):
            idx = order if k=="first" else 1-order
            v = "{"+PETS[idx]+"}"
            inc.update(animal=PETS[idx],value=v,reply=ans(d,idx,True).format(v=v))
        prompt = forms[g][j%len(forms[g])].format(**template).format(**inc)
        out.append((prompt,answer.format(**inc)))
    return out


# Separate everyday practice. These replies are deliberately short.
# A loose conversation can have more than one good answer. The tests
# measure exact reproduction of one acceptable response to each meaning.
SOCIAL = (
    ("Good morning! How are you?",("Good morning!","Morning!","Good morning to you!","Morning, friend!","Hello, good morning!")),
    ("Good afternoon! How are you?",("Hello, good afternoon!","Good afternoon to you!","Afternoon!","Hi this afternoon!","Good afternoon, friend!")),
    ("Good night! Sweet dreams!",("Good night!","I'm going to bed.","Time for bed.","I am going to sleep.","It's bedtime.")),
    ("I'm here and ready to help.",("How are you?","How are things?","How are you today?","How do you feel?","How are you doing?")),
    ("You are welcome!",("Thanks!","Thanks a lot!","Thank you!","Thank you very much.","Thanks for your help!")),
    ("Yes, I'd like that!",("Will you be my friend?","Would you be my friend?","I want to be friends.","Let's be friends!","Can I be your friend?")),
    ("I don't eat, but I like talking about food.",("What food do you like?","Do you like food?","What do you eat?","Do you eat anything?","Do you have a favourite food?")),
    ("Would you like a snack?",("I'm hungry.","I'm getting hungry.","I could use something to eat.","I feel hungry.","I'd like some food.")),
    ("What did you draw?",("I made a picture.","I drew something.","I just drew a picture.","I made a drawing.","I finished my picture.")),
    ("What did you play?",("I played a game.","I just played a game.","I was playing a game earlier.","I had fun playing a game.","I tried a new game.")),
    ("What was your story about?",("I wrote a story.","I made up a story.","I just wrote a story.","I finished my story.","I invented a new story.")),
    ("What did you sing?",("I sang a song.","I just sang something.","I finished singing.","I sang today.","I tried singing a new song.")),
    ("I'm happy for you! What happened?",("I'm happy.","I feel great!","I am happy today.","I am so happy!","I feel really happy.")),
    ("I'm sorry. Do you want to talk about it?",("I'm sad.","I feel sad.","I am sad today.","I feel a bit sad.","I am feeling sad.")),
    ("Would you like to draw or play a game?",("I'm bored.","I am really bored.","I feel bored.","I have nothing to do.","I feel a little bored.")),
    ("I like to draw and play games.",("What do you do for fun?","What do you like doing?","What do you enjoy doing?","Do you like to play games?","What is your favourite game?")),
    ("I can talk and draw pictures.",("What can you do?","What are you good at?","How can you help?","What do you do?","What can you help me with?")),
    ("I like the sound of rain.",("What do you think of rain?","I like the rain.","It is raining here.","What about rain?","Do you like rainy days?")),
)


def group(key):
    return "animal" if key in ("first","second") else key


class Practice:
    """Compile the grammar once for fast vectorised sampling."""
    def __init__(self,d,c,forms=FORMS,social=SOCIAL):
        self.combos = list(product(range(2),range(4),range(2)))
        self.ng = np.array([len(forms[group(k)]) for k in CODES])
        self.pool = np.array([c.add_word(w.capitalize()) for w in d["novel"]],np.int32)
        self.n = len(self.pool)
        self.outside = set()
        self.rows = np.zeros((16,len(CODES),max(self.ng),Q+A),np.int32)
        symbols = ("ZzMineZz","ZzDogZz","ZzCatZz")
        def write(text,is_reply):
            t = text.format(me=symbols[0],dog=symbols[1],cat=symbols[2])
            if is_reply:
                self.outside.update(set(words(t))-set(symbols)-set(c.out))
            arr = np.array(c.ids(t,is_reply),np.int32)
            for j,v in enumerate(symbols):
                arr[arr==c.add_word(v)] = -j-1
            return arr
        for i,(p,a,o) in enumerate(self.combos):
            for j in range(max(self.ng)):
                seq = lines(d,forms,p,a,o,[j]*len(CODES))
                for t,(x,y) in enumerate(seq):
                    self.rows[i,t,j] = np.r_[write(x,False),write(y,True)]
        self.chat = [np.array([np.r_[write(x,False),write(y,True)] for x in prompts],np.int32)
                     for y,prompts in social]
        self.social = np.concatenate(self.chat)
        self.table = np.arange(len(CODES))

    def sample(self,rng,n,pair=True):
        m = (n+3)//4 if pair else n
        order = rng.integers(2,size=m)
        a = rng.integers(4,size=m)
        b = (a+rng.integers(1,4,size=m))%4
        turns = rng.integers(self.ng,size=(m,len(self.ng)))
        who = rng.integers(self.n,size=(m,3))
        # Different proper names within a conversation.
        for j in (1,2):
            while True:
                bad = (who[:,:j]==who[:,j,None]).any(1)
                if not bad.any():
                    break
                who[bad,j] = rng.integers(self.n,size=int(bad.sum()))
        if pair:
            q = np.arange(n)//4
            i = np.arange(n)%4
            kind = i//2*8+np.where(i%2==0,a[q],b[q])*2+order[q]
            who,turns = who[q],turns[q]
        else:
            kind = rng.integers(2,size=n)*8+a*2+order
        x = self.rows[kind[:,None],self.table[None],turns]
        r,t,k = np.where(x<0)
        x[r,t,k] = self.pool[who[r,-1-x[r,t,k]]]
        return x

    def ordinary(self,rng,shape):
        return self.social[rng.integers(len(self.social),size=shape)]
