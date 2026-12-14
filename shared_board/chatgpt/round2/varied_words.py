"""Q1R. More ways to practise talking. The inference code never imports this module."""
from social_course import FORMS,SOCIAL,Practice
from lessons import words,Q

MORE = {
    "hello":(
        "Are you awake?","Hello, are you around?","Hey, are you free?","Hi, it's me!",
        "Hey, can I join you?","Is there anybody there?","Hello, it's nice to meet you.",
        "Hello, can you hear me?","Hello, I just got here.","Hi, shall we chat?",
        "Hi, let's have a chat.","Hello, I need someone to talk to.","Hi, I'm back.",
        "Can we chat for a while?","Is anybody listening?","Hello, who's there?",
        "Hi, good to see you!","Greetings!","Can we start talking?",
    ),
    "user":(
        "Let me introduce myself. I'm {x}.","My first name is {x}.","They call me {x}.",
        "I usually go by {x}.","{x} here.","{x} speaking.","Here I am, {x}.",
        "It's {x}.","The name I use is {x}.","You may call me {x}.",
        "You can just call me {x}.","My nickname is {x}.","My name is really {x}.",
        "I answer to {x}.","{x} is what people call me.","Just use {x} for me.",
        "If you want my name it's {x}.","I'm known as {x}.","My family calls me {x}.",
        "I like to be called {x}.","I like people to call me {x}.","Please use {x}.",
    ),
    "animal":(
        "I have a {p}. It's called {x}.","My little {p} is called {x}.","My pet {p} is {x}.",
        "This is {x}, my {p}.","Here is my {p} named {x}.","My dear {p} is named {x}.",
        "I call my little {p} {x}.","My {p} is known as {x}.",
        "There's my {p}, {x}.","My {p} responds to {x}.","We call the {p} {x}.",
        "I picked {x} for my {p}.","I chose the name {x} for my {p}.",
        "The {p} I have is called {x}.","I own a {p} called {x}.",
        "The name I chose for my {p} is {x}.","My {p} is called {x} at home.",
    ),
    "visitor":(
        "My {p} has come to see us.","My pet {p} came by.","My {p} is sitting with me.",
        "I brought my {p} over.","Look who's here, my {p}!","My {p} is here today.",
        "Here comes my {p}.","My little {p} has arrived.","My {p} joined me.",
        "My {p} is right here.","I've got my {p} with me.","My {p} just arrived.",
        "My {p} came along too.","I came with my {p} today.","My {p} is coming in.",
        "My {p} is here to play.","Say hello to my {p} who just arrived.",
        "My {p} is here to see you.","I'm here with my {p}.","My {p} came to visit me.",
        "I've brought my pet {p} today.","It was my {p} that came in.",
    ),
    "together":(
        "Please say hello to me and my pet.","Greet both of us.","Hi to us both?",
        "Could you say our names together?","Please greet me and the one who is here.",
        "Say hello to each of us.","Say hello to both of us by name.",
        "Can we both get a hello?","Please say hi to us together.","Can you say both our names?",
        "Could you welcome us both?","Tell us both hello.","Please say hello using our names.",
        "Will you greet us by name?","Can you say hello to me and my visitor?",
        "Say hello to both of us.","Can you greet the pair of us?",
        "Greet us using both of our names.","Give us both a greeting.",
    ),
    "options":(
        "Could you give me some ideas?","What activities can we try?","What could we try together?",
        "Would you suggest something fun?","What can the two of us do?",
        "Give us a few choices.","Name some games we could play.","Help us pick an activity.",
        "What would be fun?","What fun can we have?","Tell us our options.",
        "What shall we do?","Can you offer us some ideas?","How should we spend our time?",
        "We need something to do.","Any suggestions for us?","What do we do next?",
    ),
    "choice":(
        "We can {a}.","We would like to {a}.","Why don't we {a}?",
        "Let's try to {a}.","I'd prefer to {a}.","How about we {a}?",
        "Maybe we could {a}.","How about if we {a}?","We choose to {a}.",
        "I feel like we should {a}.","My choice is to {a}.","Can we {a} together?",
        "I picked the one where we {a}.","Shall we {a}?","Let's {a} this time.",
        "It would be nice to {a}.","We'd love to {a}.","I'd really like to {a}.",
        "I think I want to {a}.","Let's just {a}.","I say we {a}.",
    ),
    "join":(
        "Is my pet welcome to join?","Can we include my pet?","Will you let my pet join me?",
        "Could my pet do this too?","Can the pet I brought do that with me?",
        "Can my pet be included?","Could my pet come along too?","Please bring my pet into it.",
        "Will my pet be able to do that?","Can my pet do the same thing?",
        "May my pet take part?","Can my pet join in too?","Can my pet give it a try?",
        "What if my pet wants to play too?","Is it okay for my pet to join us?",
        "Can I let my pet join in?","Could my pet help us with that?",
        "Can the one I brought join in?","Would it be all right if my pet joined us?",
    ),
    "other":(
        "Can my other pet play too?","Can I ask my other pet to join?",
        "Is my other pet welcome?","The other one too?","What about the other pet then?",
        "Can the other one do it with us?","What can my other pet do?",
        "How about my other pet?","What if we add the other one too?",
        "Can we bring my other pet along?","Can I invite my other pet as well?",
        "May my other pet join us?","Does my other pet get to play?",
        "Could the other one take part as well?","Would you include my other pet?",
        "What about the one I left at home?","Can the other pet come with us?",
        "Will you let my other one try?",
    ),
    "remember":(
        "Remind me who visited us.","Who came with me today?","Who did I bring?",
        "Which one of my pets was visiting?","Who was with me when I got here?",
        "Who was my visitor?","Which pet arrived with me?","What pet came along?",
        "Can you remember the pet I brought?","Tell me who came to see us.",
        "Who came in here first?","Which of my pets came along with me?",
        "What was the name of my visiting pet?","Who was with me at first?",
        "Which of my pets did you meet today?","Who was visiting me?",
        "Which one was here in the beginning?","Who dropped in?",
    ),
    "bye":(
        "I have to leave.","I must be going.","Goodbye for now!",
        "I have to say goodbye.","I'm off. Bye!","It's time for me to leave.",
        "I am going now.","I've got to go.","That's it for today.","Talk to you soon!",
        "I will see you soon.","It's time to say bye.","Catch you later!",
        "I must go home.","We have to go now.","I'm heading off.","Take care. Bye!",
        "I need to leave.","I'll be back later.","That was fun. Bye!",
    ),
}

EACH = (
    ("Have a good morning.","Morning to you!","Hi, it's morning!","Hello this fine morning!"),
    ("What a nice afternoon!","Have a good afternoon.","This afternoon I wanted to say hi.","Good afternoon to you too."),
    ("Night!","I'm going to sleep.","It's time to sleep.","I'll say good night.","Sleep well!","It's late. Good night!"),
    ("How are you feeling?","Are you doing well?","Are you all right?","How have you been?","How's it going?"),
    ("Thank you for that.","I really appreciate your help.","Thanks so much.","Thanks for that."),
    ("Let's be friends.","Will you be friends with me?","I would like you to be my friend.","Want to be friends?"),
    ("What do you eat for lunch?","What is your favourite thing to eat?","Do you eat anything?","Do you like to eat?"),
    ("I want lunch.","I want a snack.","I want something to eat.","I am getting hungry.","I need food."),
    ("I have made a picture.","I have been drawing.","I did a drawing.","I drew a picture for you.","I finished my picture."),
    ("I have been playing a game.","I played a new game.","I just played games.","I've finished my game."),
    ("I wrote my first story.","I've been writing a story.","I have written a story.","I've made up a story."),
    ("I have been singing.","I've been singing a song.","I just sang.","I sang a new song."),
    ("I'm feeling happy.","I feel happy.","I am very happy.","Things are going well.","I feel good."),
    ("I feel sad.","I am a little sad.","I'm really sad.","I'm feeling down.","I'm feeling unhappy."),
    ("I feel bored.","I'm very bored.","I have nothing to do.","There is nothing to do.","This is boring."),
    ("What do you like to do?","What do you do for enjoyment?","What is your favourite activity?","What do you play?"),
    ("How can you help me?","What are you able to do?","What things do you do?","What are you good at doing?"),
    ("It is raining.","What do you think when it rains?","I am watching the rain.","I like rainy days.","It's raining outside."),
)

PRE = ("Well, ","Oh, ","All right, ","By the way, ","So, ","You know, ","Okay, ")
REQUEST = (" please"," if that's okay"," for us"," for me")
ADVICE = ("I'm curious. ","Tell me, ","I'd like to know, ","I was wondering, ")


def expand(q):
    out = [q]
    line = q if q.split()[0] in ("I","I'm","I'd","I've") or q.startswith("{x}") else q[0].lower()+q[1:]
    out += [v+line for v in PRE]
    if q.endswith("?"):
        out += [v+line for v in ADVICE]
    if q.lower().startswith(("say ","could you ","can you ","tell us ","give us ","will you ")):
        if not any(v in q.lower() for v in ("please","for us","for me")):
            out += [q[:-1]+v+q[-1] for v in REQUEST]
    return [v for v in out if len(words(v.format(x="Abcd",p="cat",a="tell a story")))<=Q]


def widen(group):
    return tuple(dict.fromkeys(candidate for text in group for candidate in expand(text)))


def expand_all():
    return {k:widen(old+MORE[k]) for k,old in FORMS.items()}


def everyday():
    return tuple((a,widen(q+e)) for (a,q),e in zip(SOCIAL,EACH,strict=True))


class Varied(Practice):
    def __init__(self,d,c):
        super().__init__(d,c,expand_all(),everyday())
