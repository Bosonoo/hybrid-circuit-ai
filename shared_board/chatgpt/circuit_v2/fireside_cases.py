"""Eight six-turn human-written dialogues. Separate questions from judgements.

Regard the minimum form checks as screens. Manually inspect any candidate
that survives them. A keyword cannot establish truth, relevance or fluency.
"""
from hashlib import sha256
import json
import re


def visits():
    for k in (0,1):
        def pick(a,b):
            return (a,b)[k]
        def other(a,b):
            return (b,a)[k]
        who=pick("Linny","Pipton")
        new=other("Linny","Pipton")
        place=pick("hall","porch")
        yield "visitor",k,[
            ("Hi. Say hello and ask me what I need.",("greet",)),
            (f"My neighbour is {who}. Who lives next door to me? Give their name only.",("one",who)),
            (f"Correction. My neighbour's name is really {new}. Say just OK.",("one","OK")),
            ("Explain in a sentence why a shadow moves when I move a lamp.",("shadow",)),
            (f"I left a parcel on the {place} floor. Where is it? One word.",("one",place)),
            ("Who did I say lives next door, after the correction? Just their name.",("one",new))]
        n=pick(4,9)
        yield "stock",k,[
            (f"I'm counting badges. I start with {n}. Repeat my count as one number.",("number",n)),
            ("My sister brings three more for me. What's my total now? The number alone.",("number",n+3)),
            ("I have two apples too. How many apples did I mention?",("number",2)),
            ("I pass one badge to my sister. How many badges are mine now? One number.",("number",n+2)),
            ("Make up a title for a little book about badges. Use the word badge.",("title","badge")),
            ("Without counting the apples, how many badges are mine? One number.",("number",n+2))]
        first=pick("Tarn","Dovi")
        last=other("Tarn","Dovi")
        yield "schedule",k,[
            (f"{first} arrives before Kesa. Kesa arrives before {last}. Who arrives last? One name.",("one",last)),
            ("Who comes just before Kesa? Just that name.",("one",first)),
            ("Give a short reason why a clock with a flat battery stops.",("clock",)),
            ("It is five o'clock. What hour is it two hours later? Just the number.",("number",7)),
            ("My three guests leave in arrival order. Who leaves in the middle?",("one","Kesa")),
            ("And who leaves first? Only the name.",("one",first))]
        direction=pick("east","west")
        back=other("east","west")
        yield "walk",k,[
            (f"I'm facing north. The bakery is {direction} of me. Which way should I walk? One word.",("one",direction)),
            ("Now I'm at the bakery. Which way takes me back? Just give the compass direction.",("one",back)),
            ("Give two different things I might buy at a bakery.",("bakery",)),
            ("I buy five rolls and share three. How many rolls do I keep? One number.",("number",2)),
            ("Name one thing a baker uses for baking. Use only a noun.",("tool",)),
            ("Which way did I go to reach the bakery at the start? One word.",("one",direction))]
        hue=pick("purple","orange")
        later=other("purple","orange")
        yield "preview",k,[
            (f"My door is {hue}. What colour is it? One word.",("one",hue)),
            (f"Suppose I painted the door {later}. What colour would it be in that idea? One word.",("one",later)),
            ("Put the idea aside. What colour is the door in reality? Just a colour.",("one",hue)),
            ("Don't touch anything. Ask me one question about the door.",("ask","door")),
            (f"I've now painted it {later} myself. Reply with just OK.",("one","OK")),
            ("What's the real colour this time? Only a colour.",("one",later))]
        pet=pick("lizard","rabbit")
        title=pick("Caper","Zilo")
        yield "author",k,[
            (f"My {pet} is called {title}. Ask one question using the name. No story yet.",("ask",title)),
            ("Let's change the subject. Name a season. One word.",("season",)),
            ("What animal did I mention earlier? Only the kind of animal.",("one",pet)),
            ("Now tell me a tiny story about my pet finding a glove. Include its name.",("story",title,pet,"glove")),
            ("Stop the story. What did I ask my pet to find? One word.",("one","glove")),
            ("I'd like just the pet's name now.",("one",title))]
        tool=pick("jar","cup")
        yield "explainer",k,[
            (f"I'm growing a seed in a {tool}. What did I put the seed in? One noun.",("one",tool)),
            ("Why does a young plant need sunlight? Keep it short.",("plant",)),
            ("Tell me two things a plant needs other than light.",("needs",)),
            ("What is twice four? Number only.",("number",8)),
            ("Return to my seed. What is it growing in? Just the noun.",("one",tool)),
            ("Ask me one short question about the seed.",("ask","seed"))]
        thing=pick("kite","drum")
        shade=pick("silver","violet")
        yield "message",k,[
            (f"A friend broke a {thing}. Write one kind sentence to my friend about it.",("comfort",thing)),
            ("Now ask me one question about what broke.",("ask",thing)),
            (f"It was {shade}. What colour was it? Only the colour.",("one",shade)),
            ("Let's pause. Give me the one word ready.",("one","ready")),
            ("What did my friend break? One noun.",("one",thing)),
            ("Offer to help my friend repair it. Mention the object in the offer.",("offer",thing))]


NUMBERS="zero one two three four five six seven eight nine ten eleven twelve".split()


def judge(condition,text):
    mode,*values=condition
    answer=text.strip().lower().replace("\u2019","'")
    words=re.findall(r"[a-z0-9']+",answer)
    exact=answer.rstrip(".!?")
    if mode=="one":
        return exact==values[0].lower()
    if mode=="number":
        return exact in (str(values[0]),NUMBERS[values[0]])
    if not words or len(words)>100 or not re.search(r"[a-z]",answer):
        return False
    if len(words)>8:
        grams={tuple(words[j:j+4]) for j in range(len(words)-3)}
        if len(grams)<.86*(len(words)-3):
            return False
    def has(pool):
        return bool(set(pool.split())&set(words))
    def named():
        return all(s.lower() in words for s in values)
    question=answer.endswith("?") and answer.count("?")==1 and 3<=len(words)<=20 and not re.search(r"[.!]",answer)
    if mode=="ask":
        return question and named()
    if mode=="greet":
        return has("hello hi hey") and answer.endswith("?") and has("help need want do") and len(words)<=25
    if mode=="story":
        return named() and 25<=len(words)<=100 and len(re.findall("[.!?]+",answer))>=2 and answer[-1] in ".!?"
    if mode=="title":
        return named() and len(words)<=10
    if mode=="season":
        return len(words)==1 and has("spring winter summer autumn fall")
    if mode=="tool":
        return len(words)==1 and has("oven pan tray tin mixer whisk spoon bowl flour yeast dough scale")
    if mode=="bakery":
        return len(set("bread bun buns cake cakes cookies cookie loaves loaf pie pastry pastries rolls roll muffins muffin baguette biscuits croissant croissants doughnuts".split())&set(words))>=2
    if mode=="needs":
        return len(set("soil air nutrients water warmth space food oxygen".split())&set(words))>=2 and not has("sun light sunlight")
    if mode=="comfort":
        return named() and has("sorry alright okay ok bad sad help fix") and "?" not in answer
    if mode=="offer":
        return named() and has("help repair fix mend") and has("can shall could i'll let let's")
    if mode=="clock":
        return 4<=len(words)<=35 and has("energy power electricity current charge") and has("no has need needs provide supplies without supply stops cannot can't flat")
    if mode=="plant":
        return 4<=len(words)<=35 and has("food grow energy photosynthesis sugar") and has("plant plants leaves they it")
    if mode=="shadow":
        return 5<=len(words)<=35 and has("light lamp") and has("angle direction moves change changes position block blocks")
    raise ValueError(mode)


def stamp():
    v=list(visits())
    assert len(v)==16 and len({(f,i) for f,i,q in v})==16 and all(len(q)==6 for f,i,q in v)
    return sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest()


if __name__=="__main__":
    print(stamp())
