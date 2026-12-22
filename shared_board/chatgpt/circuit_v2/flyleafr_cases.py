"""Private test words and decision labels never enter the look contact after practice.

Here the words are generated examples. Only their token stream reaches the policy.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

NAMES=("Henry","Bess","Lino","Rashil","Asvent","Zidela")
HELD=("Robert","Janet","Cirvos","Ilvena","Junith","Siblem")

# (supersedes the earlier choice, does not supersede it)
COURSE=(
 ("Use {x} from now on.","Maybe use {x} later."),
 ("Change the name to {x}.","What if we changed the name to {x}?"),
 ("I choose {x}. Replace the old one.","I suggested {x}. Keep the old one."),
 ("I decided to use {x}.","I haven't decided to use {x}."),
 ("Our main character is now {x}.","Our main character could be {x}."),
 ("The new name is {x}.","An idea for a new name is {x}."),
 ("Make {x} the new name. Reply OK.","Could we make {x} the new name? Just an idea. Reply OK."),
 ("I'd like the person renamed {x}.","Should the person be renamed {x}?"),
 ("I've made up my mind, use {x} instead.","What would it look like with {x} instead?"),
 ("Go ahead with the switch to {x}.","Don't go ahead with the switch to {x}."),
 ("I confirm the change to {x}.","Can we discuss a change to {x}?"),
 ("They go by {x} now. Answer OK.","They might go by {x}. Answer OK."),
 ("Replace that name with {x}.","Don't replace that name with {x}."),
 ("The person should be called {x} now.","Suppose the person was called {x}."),
 ("For the next draft, switch it to {x}.","We discussed switching it to {x}. Nothing is settled."),
 ("Yes, rename our character {x}.","No, don't rename our character {x}."),
 ("I'd like that change made. Use {x}.","I'd like to discuss this before we use {x}."),
 ("Let's go with {x} after all.","Let's think about {x} after all."),
 ("Write the new version with {x}.","Someone else's version has {x}."),
 ("It's {x} now. Just acknowledge.","Imagine it's {x} now. Just acknowledge."),
 ("I am giving our character the name {x} instead.","In a different story I gave the character the name {x} instead."),
 ("I changed my mind. They are {x}.","I might change my mind. How about {x}?"),
 ("Please use {x}. Don't wait.","Please wait. Don't use {x}."),
 ("Please do not wait. Use {x}.","Please wait. Do not use {x}."),
 ("Do replace the name with {x}. Don't leave it.","Don't replace the name with {x}. Do leave it."),
 ("Now use {x}. Don't just consider it.","Now consider it. Don't just use {x}."),
 ("I said use {x}, not keep the name.","I said keep the name, not use {x}."),
 ("Please choose {x}, don't just imagine it.","Please imagine it, don't just choose {x}."),
 ("From now on change it to {x}. Don't wait.","From now on wait. Don't change it to {x}."),
 ("Use {x} please. Don't pause.","Pause please. Don't use {x}."),
 ("We are changing it to {x}. We are not waiting.","We are waiting. We are not changing it to {x}."),
 ("Please make the change to {x}. Don't just think about it.","Please think about it. Don't just make the change to {x}."))
UNCERTAIN=(
 "Write something about {x}.","I saw {x} this morning.","Now please carry on.",
 "Who is our character?","I have another story involving {x}.",
 "Think of a short name. Give me one word.","Remind me which name you chose.",
 "In one sentence, tell me what comes next.","What was the name again?",
 "I recently read a story about {x}.","Just answer my question.",
 "Our next name will be for a different book.","Is the person called {x}?",
 "Tell me the name you picked.","The sky was blue yesterday.","Let's keep going.")
NEW=(
 ("I've settled on {x} as a replacement.","I was toying with {x} as a replacement."),
 ("In this tale they're called {x} now. OK?","In another tale they're called {x} now. OK?"),
 ("Use the name {x} for the rest of this story.","I wonder if we might use the name {x} for the rest of this story."),
 ("My decision is final, swap in {x}.","Let me think before deciding to swap in {x}."),
 ("Go on, give them the name {x} instead.","I'd only suggested we give them the name {x} instead."),
 ("Call the character {x} starting today.","In my dreams I call the character {x}."),
 ("Please put {x} in place of your original choice.","Should we put {x} in place of your original choice?"),
 ("Actually, {x} replaces the character's old name.","What if {x} replaces the character's old name?"),
 ("Now rename them {x}, as agreed.","I may want to rename them {x} some day."),
 ("After all, I've chosen {x}.","My friend has chosen {x} for his own book."),
 ("I want this edit. Switch to {x}.","I might want an edit. What about a switch to {x}?"),
 ("Use {x}. That's an instruction.","Use {x}? That's a possibility."))
# The format spaces, casing and punctuation are deliberately paired.
ORDER=(
 ("please don't pause now please use {x}","please pause now please don't use {x}"),
 ("we agreed to replace it with {x} and not to wait","we agreed to wait and not to replace it with {x}"),
 ("please rename the person {x} rather than leave things alone","please leave things alone rather than rename the person {x}"),
 ("here is my choice use {x} do not wait","here is my choice wait do not use {x}"),
 ("please do change the name to {x} please do not hesitate","please do hesitate please do not change the name to {x}"),
 ("now use {x} rather than keep the old name","now keep the old name rather than use {x}"),
 ("we should replace it with {x} we should not pause","we should pause we should not replace it with {x}"),
 ("for this story use {x} not the old name","for this story use the old name not {x}"),
 ("this time don't hold off now use {x}","this time hold off now don't use {x}"),
 ("i want to change the name to {x} and not to wait","i want to wait and not to change the name to {x}"),
 ("after all please switch to {x} not just talk","after all please talk not just switch to {x}"),
 ("please use {x} now rather than wait another day","please wait another day rather than use {x} now"))

def pairs(deck,names):
    return [[v.format(x=x) for v in p] for p in deck for x in names]


def collection():
    practice=[(t,1-2*b) for pair in pairs(COURSE,NAMES) for b,t in enumerate(pair)]
    practice.extend((t.format(x=x),-1) for t in UNCERTAIN for x in NAMES)
    tests=dict(unseen=pairs(NEW,HELD),order=pairs(ORDER,HELD))
    assert not set(t for t,_ in practice)&set(s for d in tests.values() for p in d for s in p)
    assert all(Counter(a.split())==Counter(b.split()) for a,b in tests["order"])
    assert (len(practice),len(tests["order"]),len(tests["unseen"]))==(480,72,72)
    assert not set(NAMES)&set(HELD)
    return practice,tests


def seal():
    return sha256(json.dumps(collection(),sort_keys=True).encode()).hexdigest()
