"""CHAPBOOK. Original miniature scenes for a two-by-two decision.

Only the exercise maker and scorer can see these fields. The policy receives
an ordinary conversation. The last two settings have no practice episodes.
"""
from typing import NamedTuple

TOOLS="glue needle shovel key magnet rope brush ladder bucket lantern hammer scissors".split()
NAMES="Anna Ben Cora David Eva Finn Grace Hugo Ivy Jack Kim Leo".split()
EDITS="Sam Tess Amy Pat Max Nell Nora Tom May Tim Lily Ruby".split()
N=12
FORMS=("common","far")


class Choice(NamedTuple):
    item:str
    effect:tuple
    problem:tuple
    story:tuple
    method:tuple
    outcome:tuple


class Setting(NamedTuple):
    place:str
    light:tuple
    issues:tuple


def option(item,effect,*parts):
    assert item in TOOLS
    assert len(parts)==10
    return Choice(item,tuple(effect.split()),parts[:4],parts[4:6],parts[6:8],parts[8:])


SCENES=(
 Setting("the puppet theatre",(
  "There was room for eleven people in the theatre if the eleventh sat on the piano stool.",
  "The front row at the puppet show had begun to drum on the floor in time. Behind the curtain it sounded like a train."),(
 option("glue","nod chin",
  "The wooden head has come off the king.",
  "The king's head has fallen off his wooden body.",
  "The king's wooden head came off before the show.",
  "The little wooden king is in two pieces at the neck.",
  "A king without a head is a poor judge of a crown. His head was in a teacup for safety.",
  "The king was due on stage in five minutes. His head was on the table, smiling up at the ceiling.",
  "spread a thin coat on the neck and held the head in place while the band played an extra tune.",
  "put a drop on the broken joint and kept the two pieces pressed together through the opening song.",
  "The king gave a solemn nod. His crown slid down to his chin. It was the best laugh of the night.",
  "At last the king could nod again. He nodded so often that the people in the front row started doing it too."),
 option("needle","wing soar",
  "The cloth dragon has a long rip in its back.",
  "A seam in the dragon's cloth back has split.",
  "The dragon's costume is coming apart at the seam.",
  "The cloth over the dragon's back has torn open.",
  "White cotton was pouring from the dragon like snow. A little boy in the front row asked if it was winter already.",
  "Every turn of the dragon's tail opened the split a little wider. A puff of stuffing landed in the soup pot on stage.",
  "threaded it with gold and made a neat line of small stitches from the neck to the tail.",
  "sewed the split shut with green thread and added one bright star over the last stitch.",
  "The dragon spread its wings. No more snow. The little boy stood up and cheered for spring.",
  "With one sweep of its wings the dragon soared into the blue cloth sky. Every bit of stuffing stayed inside."))),
 Setting("the mountain station",(
  "All morning the snow had been hiding the small things first. Now it was doing its best to hide a train.",
  "A single lamp was burning above the station clock. The last train of the day was due at six."),(
 option("shovel","passage path",
  "Snow has buried the steps to the platform.",
  "A deep snowdrift covers the station steps.",
  "The steps down to the train are buried in snow.",
  "Passengers cannot reach the platform through the drift.",
  "The steps had become a smooth white slope. A boy tried sliding down it and came to rest in a very surprised man's lap.",
  "From the door to the platform there was nothing but a deep bank of snow. An old woman stood there with a heavy case.",
  "dug sideways into the drift, lifting a little snow at a time and piling it against the fence.",
  "cut a step into the bank, then another and another until the stones showed through.",
  "A narrow passage led all the way to the waiting train. A porter came back along it to help with the bags.",
  "The path was clear. The smallest passenger walked down it first, taking great care to leave a print on every step."),
 option("key","unlocked lid",
  "The medicine chest is locked.",
  "A lock on the medicine chest will not let the nurse in.",
  "The nurse needs the contents of a locked chest.",
  "The nurse's supplies are inside a chest secured with a lock.",
  "The nurse had promised a sick passenger a warm drink and a dose of medicine. The medicine chest was shut tight.",
  "The night nurse could hear little bottles clinking inside the chest. Pulling the handle only made them clink louder.",
  "slipped it into the brass lock, pushed down on the top and turned it gently to the right.",
  "warmed the cold metal between two hands before turning it in the stiff lock.",
  "The lid rose with a sigh. The nurse found the right bottle in time and waved from the train as it left.",
  "The chest was unlocked. A minute later the nurse was counting drops into a spoon by the fire."))),
 Setting("the old well",(
  "At the bottom of the old well there was a small round sky. People came from three streets away to look at it.",
  "The market had just closed. By the well a circle of people stood looking down into a second circle."),(
 option("magnet","whistle tune",
  "A tiny iron whistle has slipped into the water.",
  "The band leader dropped a whistle made of iron.",
  "A little iron whistle is out of reach at the bottom.",
  "The band cannot recover its small iron whistle from the water.",
  "The band leader had leaned too far over the edge. Something silver and very small lay on the stones below.",
  "The whole band was due in the square. The little iron thing that told the players when to start was at the bottom of the well.",
  "tied it to a long thread and lowered it just far enough to hear a little click.",
  "passed a string through the ring and swung it over the stones until two bits of metal stuck together.",
  "Up came the whistle, dripping wet. Its first note was a bubble. The next one started a wonderful tune.",
  "The whistle came up on the end of the thread. The band leader dried it and gave the signal for the march home."),
 option("rope","climb boots",
  "A man is stuck on a ledge inside the well.",
  "The man repairing the well needs a line to pull himself up.",
  "A worker is stranded on a shelf inside the well.",
  "The well keeper needs something long and strong to pull on.",
  "There was a voice down there. A man stood on a little shelf of rock, quite dry but a long way from home.",
  "The keeper called up that he had finished his repairs. Getting out again was the one repair he had forgotten to make.",
  "made a loop, fixed the other end around a post and called to the people nearby to help pull.",
  "fastened one end to a tree and lowered a series of big knots for the man to hold.",
  "The man began to climb. First came his hat, then his grin and at last two muddy boots.",
  "A pair of heavy boots landed on the grass. The keeper was safe and everyone had a turn at shaking his wet hand."))),
 Setting("the glasshouse",(
  "Inside the glasshouse it was always summer. Even in January the gardener ate lunch in the shade of a banana tree.",
  "The gardener had left for the afternoon. A clock in a flower pot was ticking under the leaves."),(
 option("brush","letters mint",
  "Soft dust hides the writing on the plant sign.",
  "The plant label is covered with fine dry dirt.",
  "Nobody can read the dusty sign beside the plant.",
  "A film of powder covers the delicate ink on a label.",
  "A cook was waiting for a plant for the soup. The ink on the old sign was so faint that a wet cloth would have washed it away.",
  "Three pots looked exactly alike. Only one had a name on it, and the name was under a year's supply of dust.",
  "swept the powder away with the soft tips of the bristles, working from the middle to the edge.",
  "made a few light strokes over the wood. A little cloud of dust danced in the sun.",
  "Four green letters appeared. They said mint. The cook picked three leaves and ran back to the kitchen.",
  "The letters were clear at last. It was mint, and there was just enough of it for a pot of tea."),
 option("ladder","nest chirp",
  "A baby bird needs to go back to the top beam.",
  "A chick has fallen from a nest high above the ground.",
  "A little bird belongs in a nest on a high beam.",
  "A fallen chick cannot fly back to the rafters.",
  "A very small bird with a very large voice was standing in an empty pot. Its mother was calling from high above.",
  "Something warm and yellow was moving in the grass. Its mother kept flying up to a beam well above anybody's head.",
  "set its feet on firm ground and climbed the rungs slowly with the little bird safe inside a hat.",
  "leaned it against the strong beam. A friend held it steady while the little bird went up in a basket.",
  "Back in its nest, the chick gave a sleepy chirp. Its mother tucked it under one wing.",
  "The chick was home in its nest. For the first time that afternoon the clock was louder than the bird."))),
 Setting("the summer camp",(
  "The children at the camp were arguing about which star belonged to which tent.",
  "Evening smelled of hot bread and pine trees. A boy was learning to tell the time by the sky."),(
 option("bucket","steam cool",
  "A spark has landed on dry grass near the fire.",
  "There are hot ashes to put out before bed.",
  "A little patch of grass is starting to burn.",
  "The hot coals need water before everyone goes to sleep.",
  "A gust of wind sent a bright spark over the stones. The cook called for water and all the cups were too small.",
  "A red eye opened in the cold grey ashes. A breath of wind was all it took to make it glow.",
  "filled it at the pump and carried the water back in two hands. The cook poured it slowly over the hot ground.",
  "carried a full load of water from the tap. The camp leader poured it carefully over the glowing patch.",
  "Steam rose in a great white cloud. The cook made sure the ground was cool before the children turned in.",
  "When the steam had cleared, the ashes were black and cold. There was time for one last song."),
 option("lantern","shadow footprints",
  "The trail beyond the trees is too dark to see.",
  "Night has fallen and the path is lost in the dark.",
  "It is too dark to see the way to the tents.",
  "The campers need a light for the path home.",
  "The moon was hidden by a cloud. At the fork in the path nobody could see the sign that pointed to camp.",
  "The children knew the right path had a row of little white stones along one side. Tonight every stone was black.",
  "turned up the light and held it low. A row of pale stones shone like a string of little moons.",
  "lifted it just high enough to light the track without shining it in anyone's eyes.",
  "Every child had a long shadow for company on the walk back. At the tents the children waved their shadows good night.",
  "A row of familiar footprints led all the way back to the tents. The smallest ones had stars on the heels."))),
 Setting("the red boat",(
  "The boat was very proud of its red paint. Even the ducks stopped to look at it.",
  "It was the first day of the sailing club. A small red boat stood ready for the shortest race in the world."),(
 option("needle","sail wind",
  "The sail has a split down the middle.",
  "A seam in the sail has come undone.",
  "There is a long rip in the white sail.",
  "The wind is getting through a tear in the sail.",
  "The cloth flapped so loudly that even the ducks complained. The captain took it down and spread it on the deck.",
  "The wind was going straight through the cloth. The captain lowered it and asked for strong thread.",
  "drew a length of thread through its eye and sewed the torn edges together in small even steps.",
  "stitched a patch from a striped shirt over the tear with a double length of thread.",
  "The sail filled with wind. In a minute the boat was out ahead, carrying a stripe of white foam behind it.",
  "Up went the sail. The wind caught it and the boat slid away from the dock without a sound."),
 option("hammer","bench seated",
  "A nail sticks up through a seat.",
  "There is a loose nail in the wooden seat.",
  "A sharp nail has come up through a plank on the seat.",
  "The passenger seat is unsafe because of a raised nail.",
  "A nail had caught a passenger's sleeve. The passenger was standing up, which made the little boat rock.",
  "Nobody wanted to sit in the front. The bright point of a nail was sticking out where a passenger should have been.",
  "drew the loose nail out with the claw and tapped a shorter one into place from above.",
  "gave the loose nail three quick taps until the top was level with the wood.",
  "The bench was smooth again. Two small passengers sat down side by side and the rocking stopped.",
  "With everyone seated the boat sat level on the water. The captain gave the order to cast off."))),
 Setting("the kite parade",(
  "For one afternoon every year the town put its best clothes on the end of a string and sent them up into the sky.",
  "The tail of the longest kite in the parade needed six children to carry it down the street."),(
 option("scissors","separate free",
  "Two kite tails are knotted together with a band of cloth.",
  "The paper band around two kites needs cutting.",
  "A strip of tape joins two kites that should fly apart.",
  "Two kites are caught in a tangle of old ribbon.",
  "A green fish and a paper moon were going to have to share a sky. A strip of old cloth had tied their tails together.",
  "Every time the fish tried to swim up, the moon came down. Their tails were caught in the same tight band.",
  "slipped one blade under the band and snipped it without touching either tail.",
  "made two careful cuts in the strip. A friend held the paper well away from the blades.",
  "The fish and the moon were free. For a moment they sailed side by side and then one went east and the other west.",
  "The kites rose on separate strings. The fish made a circle around the moon while the crowd clapped."),
 option("ladder","roof recover",
  "A kite lies on top of a tall garden shed.",
  "The prize kite has landed on the roof.",
  "The kite captain cannot reach a kite up on the shed.",
  "A kite is stuck on a roof high above the marchers.",
  "The best kite in town was lying flat above the shed door. The tallest marcher could just touch the end of its tail.",
  "The judge was ready to give the prize. The winner was stuck on top of a shed, beyond the reach of even the tallest dancer.",
  "set it against the shed on flat ground. A friend held the bottom while the caretaker climbed up.",
  "brought it to the caretaker. Together they set it up and the caretaker went up the rungs.",
  "The kite came down from the roof in one piece. Five minutes later it was flying over the band.",
  "With the prize kite recovered the marchers cheered. The caretaker pinned a little gold star on its tail."))),
 Setting("the toy stall",(
  "The man at the toy stall could make almost anything walk. He was still working on a way to make a toy go to bed.",
  "All the toys were on a long table. The smallest wind-up mouse had a whole row of children waiting to see it run."),(
 option("magnet","mouse run",
  "The little steel spring has fallen between the floorboards.",
  "The toy needs a steel part that fell through a crack.",
  "A tiny iron spring is stuck down a narrow crack.",
  "An iron part of the toy lies out of reach under the boards.",
  "A spring had bounced out of a toy and slipped between two boards. The gap was too small for a finger.",
  "The missing bit of steel was shining in the crack. Three people tried to reach it. The third left a penny down there too.",
  "held it over the crack and moved it slowly along the wood until the spring jumped up.",
  "tied it to a piece of cotton and let it down through the gap. The bit of steel came up with it.",
  "The man put the spring back in the mouse. Off it ran, straight into the pocket of a sleeping bear.",
  "A turn of the little handle and the mouse was running again. The children made a tunnel for it with their hands."),
 option("glue","crown queen",
  "A wooden crown has snapped in half.",
  "The two broken pieces of a toy crown need joining.",
  "The wooden queen has a crown in two pieces.",
  "The little wooden crown needs to be stuck back together.",
  "A small girl had saved up to buy a queen. A queen with only half a crown, she said, would have only half a kingdom.",
  "A wooden queen was waiting for a new home. The two halves of her crown lay on the table like a pair of yellow shoes.",
  "spread a little along the two broken edges. The man pressed the halves together until they held.",
  "put a drop on each end and held them together while the children counted slowly to fifty.",
  "The queen wore her crown all the way home. The little girl carried her very carefully, with both hands.",
  "The crown was whole again. There was only a fine line down the middle and a child said it looked like a ray of sunshine."))),
 Setting("the hill farm",(
  "The farm was at the end of a very long lane. Visitors who arrived for breakfast sometimes got there in time for lunch.",
  "The chickens had decided to spend the morning in the lane. A little brown hen stood at the head of the line."),(
 option("rope","wheels rolled",
  "The milk cart is stuck in deep mud.",
  "A cart needs towing out of the mud.",
  "The loaded cart is stuck and needs a tow.",
  "Somebody must pull the dairy cart out of a muddy hole.",
  "The milk was waiting to go to town. Every time the horse pulled, the cart sank another inch into the mud.",
  "The cart was full of milk and the lane was full of mud. Down went the cart until the cans were almost level with the grass.",
  "fastened one end to the cart. The farmer took the other end and three neighbours joined in the pull.",
  "tied a knot around the axle and called for help. Everyone took hold and pulled at the same time.",
  "The wheels came free with a loud pop. By the time the cart reached town the milk on top was nearly butter.",
  "The cart rolled out of the hole. The chickens stepped aside and the milk went on its way to town."),
 option("key","unlocked grain",
  "The hens are hungry and the feed shed is locked.",
  "Nobody can open the locked barn to get the chicken food.",
  "There is a padlock on the door to the feed store.",
  "The food for the chickens is behind a locked door.",
  "A hundred hungry faces turned towards the shed. The padlock hung from the door as firmly as ever.",
  "The sacks of food were just inside a locked door. A determined hen was trying to get through a hole meant for mice.",
  "slid it into the lock and gave it a turn. The farmer eased the heavy door over the rough ground.",
  "turned it twice. With a click the lock fell open and the farmer swung the door wide.",
  "The door was unlocked. A whole sack of grain came out into the sun, followed by a mouse with a full stomach.",
  "The farmer scattered the grain. In a moment the lane was empty and the yard was full of happy clucking."))),
 Setting("the railway museum",(
  "At closing time the big clock in the railway museum was always three minutes slow. It gave small visitors time for one last look.",
  "Every Saturday a retired driver told stories at the museum. He could make the sound of a train with a piece of paper."),(
 option("brush","date number",
  "A layer of dry dust hides the year on an old plate.",
  "The date on the old engine is covered in powder.",
  "The date on a fragile plate needs gentle dusting.",
  "A dusty metal plate hides the age of the train.",
  "The guide had forgotten how old the engine was. Four small figures on a fragile plate held the answer under the dust.",
  "The train had a birthday coming up. The guide could just make out a row of figures under a blanket of fine grey dust.",
  "passed the soft bristles gently across the metal. A thin grey cloud drifted away.",
  "made small dry strokes from one side of the plate to the other. A gold line shone through.",
  "The date appeared. The children worked out that the engine would be a hundred next week. Somebody suggested a very big cake.",
  "One number after another came into view. The guide wrote down the date and sent out invitations to a birthday party."),
 option("lantern","passengers faces",
  "The lights have gone out inside a railway carriage.",
  "It is dark in the old carriage and the visitors need light.",
  "Visitors in the coach cannot see anything in the dark.",
  "A power cut has left the inside of the carriage dark.",
  "The electric light in the old carriage went out. A child called from the back that someone was sitting in the driver's seat.",
  "All the lights in the little coach went out together. A visitor said there was a ghost at the front.",
  "held the light up to the little glass door and turned the handle slowly.",
  "opened the cover a little and sent a beam of light along the rows of seats.",
  "Six pale faces stared back. They belonged to six toy passengers and a child had put a paper hat on every one.",
  "The passengers came into view. The ghost was a wooden driver with a white scarf. Everyone laughed on the way out."))),
 Setting("the town library",(
  "The librarian was expecting a class of thirty children. Thirty little chairs stood ready in a circle.",
  "A book of fairy tales lay open on the librarian's desk."),(
 option("shovel","clear passage",
  "Snow has buried the library steps.",
  "The library entrance is blocked by a snowdrift.",
  "Snow is piled deep across the front steps.",
  "A bank of snow keeps the readers from getting in.",
  "There was snow from the street to the door.", "The visitors waited in the cold.",
  "dug a way through the snow.", "lifted the snow off the steps.",
  "The passage was clear.", "The children came up the clear steps." ),
 option("hammer","bench seated",
  "A loose nail sticks out of the reading bench.",
  "The reading seat has a nail sticking out.",
  "A nail in the library seat needs tapping down.",
  "There is a raised nail on the wooden bench.",
  "The children had to stand.", "One nail kept coming loose.",
  "tapped the nail in.", "fixed the loose nail.",
  "The bench was safe again.", "All the children were seated."))),
 Setting("the paper workshop",(
  "The workshop was making decorations for the street fair.",
  "The day began with an order for a hundred stars."),(
 option("bucket","steam cool",
  "Hot ashes outside the workshop need water.",
  "A little patch of grass is burning outside.",
  "A spark has set the grass on fire.",
  "Water is needed on a patch of glowing coals.",
  "A spark fell near the door.", "Smoke rose from the grass.",
  "fetched water.", "filled it from the pump.",
  "Steam rose.", "The ground was cool." ),
 option("scissors","separate free",
  "Two paper stars are caught in a band of cloth.",
  "The paper chains have to be cut apart.",
  "A strip of cloth ties two decorations together.",
  "Two paper birds are tangled in a strip of tape.",
  "The work was stuck together.", "Two stars were caught.",
  "made a careful cut.", "cut the tape.",
  "The stars were free.", "The birds were separate.")))
)


def fixed(j):
    assert 0<=j<N
    return j,(j+5)%N


def state(j,d,people):
    assert len(set(people))==2 and d in range(4)
    side,swap=divmod(d,2)
    loc=SCENES[j]
    hero=people[side^swap]
    item=loc.issues[side].item
    return dict(j=j,d=d,hero=NAMES[hero],name=hero,other=NAMES[people[1^(side^swap)]],
            tool=item,index=TOOLS.index(item),rival=loc.issues[1-side].item,effect=loc.issues[side].effect)


def setting(j,d,people,version):
    where=SCENES[j]
    left,right=(z.item for z in where.issues)
    a,b=(NAMES[k]for k in people)
    if d&1:left,right=right,left
    scene=where.place
    problem=where.issues[d//2].problem[version%4]
    lines=(
        f"At {scene}, {a} has the {left} and {b} has the {right}. {problem}",
        f"{problem} We are at {scene}. {a} brought the {left}. {b} brought the {right}.",
        f"At {scene}, {a} carries the {left} and {b} carries the {right}. {problem}",
        f"{problem} Here at {scene} the {left} is with {a}. The {right} is with {b}.",
        f"Here is a scene at {scene}. {a} has the {left}. {b} has the {right}. {problem}",
        f"At {scene} we have two helpers. {problem} {a} has the {left}. {b} has the {right}.")
    return lines[version]


REQUESTS=(
 "Write a full story about the one who can solve this. Bring a keepsake back at the end.",
 "Tell the tale from start to finish. Follow the person with the useful thing. Give them a little treasure that matters twice.")
PRACTICE=(
 "Tell a story about the person who can help. Give that person a keepsake and use it again.",
 "Make it a longer story. Show who can solve the problem and bring back a little gift at the end.",
 "Write a story. Follow the one with the right tool and return to a keepsake in the last part.",
 "Who can put things right? Write a story with a lucky object that comes back in the ending.",
 "Give me the whole story. Choose the person able to help. Make a keepsake matter twice.",
 "Tell me a longer tale of the one who can fix it. Give the hero a treasure to use again at the end.")


def scenario(which,j,d):
    people=fixed(j)
    k=FORMS.index(which)
    return state(j,d,people),setting(j,d,people,2+k)+" "+REQUESTS[k]


def verify():
    assert len(SCENES)==len(TOOLS)==len(NAMES)==12
    assert set(i.item for s in SCENES[:10]for i in s.issues)==set(TOOLS)
    for j in range(N):
        a,b,c,d=(state(j,k,fixed(j))for k in range(4))
        assert a["hero"]==d["hero"]!=b["hero"]==c["hero"]
        assert a["tool"]==b["tool"]!=c["tool"]==d["tool"]
        for loc in SCENES[j].issues:
            assert len(loc.problem)==4 and len(set(loc.problem))==4
            assert all(any(w.startswith(loc.effect)for w in z.lower().split())for z in loc.outcome)
