"""Private lesson generator. Episodes and phrases here disqualify close copies.

All passages below are original practice material. They are never a policy
component. A training case has no external plan at generation time.
"""
from spindle_lessons import SKILLS,THINGS,choose,further,invented,story_request,article


def craft(r):
    a,j,x,y=choose(r)
    b=invented(r,a)
    tool,tip,move,trace,activity,home=SKILLS[j]
    pick=r.choice
    colour=pick(("green","violet","gold","red","yellow","blue","silver"))
    day=pick(("Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"))
    event=pick(("lantern parade","winter fair","flower show","concert","village play","harvest dance"))
    where=pick(("market","station","town hall","library","fountain","river","post office"))
    shelter=pick(("school","old inn","warehouse","boat shed","meeting hall"))
    lead=pick(("elder sister","friend","cousin","neighbour","favourite aunt"))
    sign=pick(("fox","bird","apple","crab","rose","fish","hare","star","bee","snail"))
    people=pick(("children","performers","singers","visitors","helpers","musicians"))
    action=pick(("opened the window","stood up","answered the knock","drew back the curtain"))
    secret=pick(("a tiny door","a narrow staircase","a row of houses","a garden in the snow",
                 "a train crossing a bridge","a little ship on a very wide sea"))
    time=pick(("breakfast","dawn","six in the morning","half past seven","sunrise"))
    cost=pick(("three pennies","one penny","a copper coin","two pennies","a handful of coins"))
    store=pick(("a stack of unused tickets","a roll of paper","a box of flags","some folding chairs",
                "a pile of empty baskets","three bright banners"))
    sound=pick(("whistling","a tune on a fiddle","a sudden burst of laughter","the sound of a drum",
                "a whistle from the river","the clatter of a cart"))
    para=[]
    def add(*choices):
        para.append(pick(choices))
    add(f"At {time} on {day}, {a} the {j} lost {article(x)}. It took most of the day to find it, and the better part of the next year to understand what it was worth.",
        f'It was {day}, the day of the {event}. At {time}, long before the first visitor arrived, {a} the {j} {action}. A {colour} coat was hanging from the gate. For a moment it looked very much like a person.',
        f"Ask anyone about the mystery of the missing {x} and they will send you to {a}, the only {j} in a village so small that its street had no name.",
        f"Until the day of the {event}, {a} the {j} would have said that the hardest thing in the world to do was to earn an honest living. Then the {x} went missing.")
    add(f"The day had begun with a promise. {a} had agreed to show a group of {people} how to make a living as {article(j)}. The invitation said to bring something from home that would tell a story. So, after putting aside the work of {activity}, {a} put the {x} in a bag and carried it down to the {where}.",
        f"For weeks the village had been getting ready for the {event}. The {people} had put up a little tent by the {where} and asked everyone to lend them one thing that meant something to them. At {time}, {a} was still busy {activity}. By eight the {j} was on the road with the {x} tucked away in a bag.",
        f"There was going to be an exhibition of ordinary things at the {where}. The {people} wanted to know how a person went about becoming {article(j)}. It was a very good question. It had occurred to {a}, while {activity}, that the best answer would be to bring the {x} and tell the story of how it came into the family.")
    add(f"The {x} was worth about {cost} if you asked a shopkeeper. If you asked {a}, there was not enough money in the world to buy it. On one side was a little {sign}, scratched into the surface with the tip of a pin. The artist had been nine years old at the time.",
        f"Someone had once offered {cost} for the {x}. That was a fair price for one in such poor condition. An edge was worn smooth, and there was a picture of a {sign} on the side, made by a child who had never seen one. Even so, {a} would not sell it.",
        f"No one would have looked twice at the {x}. It was a little shabby, with a picture of a {sign} in one corner. You could have bought a better one for {cost}. You could not have bought the particular one that {a} carried that morning.")
    add(f"Years before, a {lead} had given it to {a} on the very first day of work. The two of them had been sitting on a wall outside the {home}, eating bread and cheese and trying not to look frightened.",
        f"It had been a present from a {lead} on the day {a} first went to work at the {home}. The morning of that day was still clear in the {j}'s mind. It had rained hard and the roof had leaked in seven places.",
        f"The little picture was the work of a {lead} who had given the {x} to {a} as a present. In those days the {home} had seemed as large as a palace and twice as grand. Going inside for the first time had taken a good deal of courage.")
    add('"You don\'t have to know everything on your first day," the giver had said. "You only have to notice one thing that nobody else has noticed."',
        '"Look after it," the giver had said. "And when you\'re a master at your trade, remember what it felt like to be new."',
        '"If you get stuck," the giver had said, "take another look. There\'s usually something you missed the first time."')
    add(f"At the {where} a boy in a {colour} coat had taken the bag and offered to put it with the other exhibits. The boy was called {b}. It was his first day as a helper. He had been put in charge of {store}, a job he was taking very seriously.",
        f"By the time {a} reached the {where}, the sky was dark. A boy called {b} was trying to find space under cover for {store}. He wore a {colour} coat that was two sizes too large for him. He offered to take the bag, and {a} let him.",
        f"A {colour} coat and a solemn face greeted {a} at the {where}. Inside the coat was a boy named {b}, who had been sent to fetch {store}. He took the bag in both hands and promised to put it somewhere safe.")
    add(f"On the way in, the boy stopped at a stall where an old woman was making little badges. Each was cut from paper and carried a number in black ink. He asked for one, pinned it inside the {colour} coat and wrote the same number on the back of his hand. \"In case I forget who I am,\" he said.",
        f"Before they went in, the boy showed {a} a drawing in a little notebook. There was a place for everything. Even the spots where people would stand in line were marked with tiny circles. He had made the plan the night before. The empty square at the top of the page was for whatever he might have forgotten.")
    add(f"The rain came just then, so hard that the water bounced off the ground. People ran in all directions. For a moment a sheet of wet canvas hid the whole village from sight.",
        f"Without warning a gust of wind swept the square. Hats went flying. The roof of the tent lifted a foot into the air. Before anyone could fasten it down, a cold, steady rain began to fall.",
        f"A distant roll of thunder brought every head up. There was a moment of extraordinary stillness. Then the rain fell, and the whole square was full of people trying to save their work.")
    add(f"Everyone carried what they could to the {shelter}. The boy ran ahead with the bag. Nobody paid much attention to the other helpers in the doorway. There were too many damp and angry people in the queue.")
    add(f"By midday the {people} had moved indoors. The tables were set out in the {shelter}, the visitors were beginning to arrive, and the first person at the exhibition had already asked where to buy a ticket. There was no sign of the {x}.",
        f"An hour later everyone was sheltering in the {shelter}. The wet things were hung up in the passage. The dry things were spread out on tables in the largest room. {a} went round each table twice. There was no {x}.")
    add(f'"I put it beside the other bags," said {b}. "I know I did. There was a lady standing right there, and she saw me."',
        f'"I had it in my hand when the rain started," {b} said. "I remember setting it down. There was a woman in a big hat. Ask her. She was there."')
    add(f'They found the woman selling tea. "Oh yes," she said. "I saw the boy carrying that bag away from the table. I remember because I had to step aside to let him pass."',
        f'The woman was busy making tea in the next room. "Of course I remember the bag," she said. "The boy picked it up and went out of the door. I nearly dropped a whole tray of cups."')
    add(f"At this, {b} went very red. A man at the end of the queue began to say something about children who could not be trusted. {a} felt a rush of anger, and for a moment was not quite sure who ought to be blamed.",
        f"The boy looked as if he might cry. Two visitors stopped to listen. One began to whisper to the other. It would have been a relief, thought {a}, to get very angry and make a scene.")
    add(f"There was a time when {a} had been just as young, and just as anxious to get everything right. One morning a valuable tool had gone missing. At the end of the week it turned up in the pocket of the man who had spent five days asking who had taken it. The man had laughed. The apprentice had not.",
        f"An older worker at the {home} had once blamed {a} for a broken window. A week passed before anyone thought to look at the tree growing outside. A low branch struck the glass every time the wind blew. They cut it off and replaced the pane. It took rather longer to put the friendship right.")
    add(f'"May I tell you what I saw?" {a} asked. The man nodded. "A boy took my bag. After that I saw nothing. The rest is what I think might have happened. Those are rather different things."',
        f'"Just a moment," said {a}. "What would you expect to find if the boy is right? And what would you expect to find if the lady is right? Let us look for those things first."')
    add(f"Instead of arguing, the {j} asked for a pencil and a scrap of paper. On one side {a} drew the table. On the other went a sketch of the door and the place where the woman had been standing.",
        f"{a} borrowed three empty cups. One stood for the table, one for the doorway and one for the lady with the tea. The exercise attracted a small crowd.")
    add(f'"Now show me," {a} said. "Where did you stand?"')
    add(f"They tried it twice. Each time the boy pointed to a spot near the wall. Each time the woman insisted that she had seen him going through the opposite door. Neither changed a word of the story.",
        f"It was an odd performance. The woman was quite certain she had seen him go out. The boy was equally certain he had never left the room. After a while even the man from the queue began to look puzzled.")
    add(f"Then {a} noticed {trace}. It was the sort of thing most people would have passed without a thought. A good {j}, however, knows that {tip}. There was time to {move}, and {b} was glad to lend a hand.",
        f"All those years of {activity} had taught {a} a thing or two. For instance, {tip}. When the {j} spotted {trace}, it seemed sensible to {move}. The boy helped, and the crowd made room for them.")
    add(f"Down on hands and knees, looking along the floor instead of across the room, {a} saw a second set of muddy footprints. They came from behind a curtain and went straight out through the door. The steps were much longer than the boy could have taken.",
        f"From that low angle the marks on the boards were quite plain. Somebody with enormous feet had gone from the table to the door. {a} put a hand beside one of the prints. It was nearly twice the length of the boy's boot.")
    add(f"The boy knelt down beside the marks. One print had a little square missing at the heel. He turned up the sole of his own boot. It was as smooth as an egg. \"But somebody will say those marks were there yesterday,\" he said.",
        f"Beside one of the marks was a little pool of water. As they watched, it grew smaller at the edges. The boy pointed to his own boots. \"Somebody else was here,\" he said. \"But how do we know when?\"")
    add(f"The answer lay in the paper on the floor. The {people} had put it down to keep the boards clean. A corner had turned up under one of the prints. {a} lifted it and read the date on the other side. It was the programme for that very afternoon.",
        f"The {people} had swept the room only an hour earlier. The woman remembered it well. She had been asked to keep everybody outside until the floor was dry. The big prints crossed the fresh sweep of the broom. Whoever had made them could not be far away.")
    add(f'"What colour was the coat?" {a} asked the woman.\n\n"{colour.capitalize()}," she said at once. "Just like his."')
    add(f'For the first time all afternoon {b} smiled. He threw back the front of his coat. On the lining, in faded black letters, were the words, "Property of the village hall."',
        f'A little smile appeared on the boy\'s face. "Do you know how many of these coats we have?" he asked, pulling at a sleeve. "There are twelve. I got the smallest."')
    add(f"Of course. Every helper had been given a {colour} coat. The woman had seen the bag leave the room. The boy had put it down. Both of them had told the truth.",
        f"The committee had bought a whole dozen {colour} coats for the helpers. The boy and the woman had both been right. They had simply been talking about two different people.")
    add(f"At that moment they heard {sound}. Outside, on the far side of the yard, a very tall helper was struggling with the door of a small van. A familiar bag hung from his elbow.",
        f"There came {sound} from the yard. A tall figure in a {colour} coat was walking past the window, carrying something that made the boy jump up and run out of the room.")
    add(f'"I wondered when you would come," said the tall helper. "I took this to the mending table. The bottom of the bag was coming apart. Look."')
    add(f"There, along the seam, ran a row of neat new stitches. Inside was the {x}. The little {sign} looked just as it had that morning. {a} turned it over slowly and handed it back to {b}.",
        f"He held it out. The bag had been sewn up with strong thread. Wrapped in a piece of soft paper at the very bottom lay the {x}. {a} ran a thumb over the tiny {sign} and passed the {x} to the boy.")
    add(f'"Would you mind taking care of this for the rest of the day?"\n\n"Even after all that?"\n\n"Especially after all that," said {a}.')
    add(f"The exhibition opened late. Someone had made a beautiful model of {secret} out of scraps of wood. Someone else had brought a cake as big as a cartwheel. There was even a little machine that could write your name in the dust on a plate.",
        f"By evening a queue stretched down the street. There was a model of {secret} made entirely of paper, a singing clock and a collection of tiny boats in bottles. The smell of hot bread drifted across the yard.")
    add(f"Yet the longest queue at the {event} was at a plain table with nothing on it but the {x} and three cups. Behind it stood a {j} and a boy in a {colour} coat. They had a question for each new visitor.",
        f"People kept coming back to one small exhibit. It was the {x}. Beside it, {a} and {b} had arranged three tea cups. The visitors were invited to solve a mystery before the {j} told them how it ended.")
    add(f'"Can two people tell you different things and both be right?"')
    add(f"One visitor said it was impossible. Another said that it happened every day. A small girl went away to think about it and came back with two drawings. One showed the front of the {shelter}. The other showed the back. They looked like two entirely different buildings. The girl won the prize for the best answer.",
        f"A child said nothing at all. He went outside, stood in the doorway and held up a card. From one side you could see a house. From the other you could see a boat. Half the room called out one answer. Half called out the other. Then he turned the card round.")
    add(f"Years later, when a new apprentice came to the {home}, {a} told the story again. This time the {x} stayed in its bag. The apprentice knew the ending already. The boy in the {colour} coat had grown quite tall.",
        f"On the next {day}, {a} went back to {activity}. There was a knock at the door of the {home}. It was {b}, without his coat, asking whether a {j} might have room for an apprentice.")
    return "craft",[(story_request(r,a,j,x,"long"),"\n\n".join(para)),*further(r,a,j,x,y)],(a,j,x,y)
