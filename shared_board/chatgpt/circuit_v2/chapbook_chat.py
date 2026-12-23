"""Original short conversations. Fiction shares the interface with ordinary tasks."""

# Each story has a separate follow-up. The question is a real user turn.
# Values are never looked up at evaluation.
TALES=(
 ("a snail in a hurry",
  "A snail called {x} had promised to be at the cherry tree by noon. The clock struck eleven just as {x} reached the gate. A bus went past. So did a bicycle and a tired old dog. Then a gardener stopped to pick up a flower pot. {x} climbed inside. The pot went all the way to the cherry tree. At noon a head came out from under a leaf. 'Have I kept you waiting?' asked the snail.",
  "How did the snail get there?","In a flower pot."),
 ("an empty seat at a concert",
  "Nobody sat in the last seat. The lady who sold the tickets told {x} it was booked for a musician. Halfway through the slow movement a tiny sound came from the seat. It was a cricket. Every evening the cricket came in on a folded coat, waited for a quiet moment and joined the orchestra. That night {x} stayed to clap until the cricket gave an encore.",
  "Who was the last musician?","A cricket."),
 ("a snowman who wanted to see June",
  "The snowman outside the kitchen asked {x} what June was like. 'It smells of roses,' said {x}. 'Wait here.' A jar of petals came down from the kitchen shelf. A spoonful of rose jam went on a plate. The snowman wore the petals for buttons and the jam for a grin. For one bright hour it was June in the middle of January.",
  "What made the smile?","Rose jam."),
 ("a lost sock",
  "{x} looked in the wash basket and under the stairs. One green sock was missing. Then the cat came through the kitchen with the other sock in her mouth. {x} followed her into the cupboard. Six tiny kittens lay in a warm green bed. That evening {x} took off a pair of red socks and left them by the door.",
  "Where was the sock?","In the cupboard."),
 ("a shy magician",
  "When the magician came on stage, {x} could see a pair of shaking hands above the big black hat. A rabbit came out. It put a paw on each hand and waited. The room went quiet. The hands grew still. At last the magician smiled. 'For my first trick,' she said, 'my friend has made my fear disappear.'",
  "Which animal helped?","A rabbit."),
 ("a town where it never rained",
  "The people of the town had almost forgotten what rain sounded like. On Thursday {x} invited them into the theatre. Everyone got a paper bag of dry peas. At a wave of the hand a hundred people shook their bags very gently. On the roof, quite by chance, a pigeon began to dance. Six children ran outside with umbrellas.",
  "What did they shake?","Bags of peas."),
 ("a tiny museum",
  "{x} opened a museum in a matchbox. The first exhibit was a grain of sand from the sea. The second was a seed from a tall tree. When a neighbour complained there was no room for visitors, {x} took the whole museum to her house. 'I see,' she said. 'It is the first museum I have ever held in my hand.'",
  "What came from the sea?","A grain of sand."),
 ("the loudest baby in the world",
  "A lion came to hear the baby roar. The lion roared back. The windows shook and the dog hid in the bath. {x} put a finger to the lips and whispered a story so softly that the lion had to lean in to hear it. The baby stopped crying to listen. Before the end they were both asleep.",
  "Where did the dog hide?","In the bath."),
 ("a new moon",
  "The moon had a bite missing. Every night the bite got bigger. {x} left a plate of biscuits on the window ledge with a note asking the hungry visitor to eat the biscuits instead. A few nights later a thin silver smile appeared in the sky. On the ledge there was nothing left but crumbs and two small muddy paw prints.",
  "What was left on the ledge?","Crumbs and paw prints."),
 ("a very small detective",
  "The thief had taken a slice from the birthday cake. {x} looked at the crumbs. They ran up the side of a chair and along the table to a doll's house. Inside, a family of mice was singing. A single candle stood in the middle of the slice. The detective waited for them to finish the song before knocking on the door.",
  "Who took the slice?","A family of mice."),
 ("a talking shoe",
  "'Take me somewhere new,' said the left shoe. {x} turned around and walked backwards all the way from the gate to the house. 'I know this road,' said the shoe. 'Look up,' said {x}. From the doorstep they could see the evening star. 'I have been under a bed at this hour all my life,' the shoe whispered.",
  "What did the shoe see?","The evening star."),
 ("a train that was always on time",
  "The train arrived at noon every day. One day it arrived at eleven. {x} found the driver in the station garden with a bag of seeds. 'I have always wondered what happens here before I arrive,' he said. A bird landed on his cap. After that the train arrived at noon as usual, but there was always a little bag of seeds in the window.",
  "What was in the bag?","Seeds."),
 ("a baker on holiday",
  "The baker put a sign in the window and went to the beach. {x} was there making a castle. By lunch the baker had made a sand oven, six sand loaves and a sand pie with a seaweed crust. 'Is this really a holiday?' asked {x}. 'Oh yes,' said the baker. 'Today I can let the sea do the washing up.'",
  "Where did the baker go?","To the beach."),
 ("a cat in a shop window",
  "Every morning {x} found a different price beside the cat in the window. A pound on Monday. Two pounds on Tuesday. By Friday the cat cost a hundred pounds. 'Is she getting better at catching mice?' asked {x}. The shopkeeper laughed. 'Every time somebody offers to buy her, I find I like her a little more.'",
  "Why did the price rise?","The shopkeeper wanted to keep her."),
 ("a painter who had run out of red",
  "There was one apple left to paint. {x} squeezed the tube until it was flat. Nothing came out. Across the room a little boy was eating an apple. He took another bite. 'Could I borrow that?' asked {x}. The next morning a picture of an apple tree hung in the gallery. From the lowest branch hung one real apple on a string.",
  "What was unusual about the apple?","It was real."),
 ("a letter from tomorrow",
  "The letter said, 'Take the long way home.' It was signed {x}, in the very handwriting of the child who opened it. On the long road home {x} met a lonely puppy. The puppy followed all the way to the door. Next morning they sat down together at the desk. The puppy licked a stamp. {x} began to write.",
  "What followed the child home?","A puppy."),
 ("a lighthouse without a lamp",
  "When the lamp went out, {x} put a candle in the window. A neighbour put one in the next window. Soon the whole street was shining. The little fishing boat followed the line of lights into the harbour. Its captain counted the candles twice. 'We went out with one lighthouse,' she said, 'and came home to fifty.'",
  "What lit the windows?","Candles."),
 ("a king who could not sleep",
  "The king tried a softer pillow. He tried a bigger bed. At midnight he sent for {x}, who looked at him for a long time. 'May I take your crown?' The king sat up. 'I was wondering what was making that noise.' A minute later the crown was on the floor, a tiny bell inside it was still, and the king was fast asleep.",
  "What made the noise?","A tiny bell."),
 ("a garden in space",
  "Every morning {x} caught a drop of water as it floated past the cabin window. By the end of the week there was enough for one seed. When it grew, its roots went towards the wet cloth and its leaves went towards the sun. The captain turned the ship around. The little plant took all afternoon to turn around too.",
  "Which way did the leaves grow?","Towards the sun."),
 ("an owl at the breakfast table",
  "The owl arrived in a nightcap. {x} poured out two cups of tea. 'Good morning,' said {x}. 'Good night,' said the owl. They ate toast and watched the sun climb over the hill. When the plates were empty the owl closed its eyes. That was how two friends learned to have breakfast and supper at the same time.",
  "What did they eat?","Toast."))

TALK=(
 ("Hello there!","Hello! How are you today?","A bit tired.","Would you like to talk or take a rest?"),
 ("Can we have a chat?","Of course. What's on your mind?","My new puppy.","What have you named your puppy?"),
 ("Are you there?","Yes, I'm here.","I have some good news.","I'd love to hear it."),
 ("I finished my book!","What was your favourite part?","I loved the ending.","What made it work for you?"),
 ("What are you doing?","I'm listening to you.","Can I ask something?","Of course."),
 ("I lost my place.","What were you working on?","A painting.","Tell me about the last thing you painted."),
 ("I don't know how to start.","What would you like to make?","A story.","Who should it be about?"),
 ("Would a dragon make the story too scary?","It depends on the dragon. It could be friendly.","Just talk about it for now.","What if it was afraid of people?"),
 ("Do you have a favourite colour?","I like blue. What about you?","I prefer green.","What kind of green do you like?"),
 ("Could we change the ending?","What would you like to change?","No changes yet.","All right. I'll leave it alone."),
 ("Can you tell stories?","Yes. What sort of story would you like?","I haven't decided yet.","We can wait."),
 ("Should I write about a dog or a mouse?","A mouse might see things we miss.","Don't start the story.",""),
 ("What might happen if the door was open?","Someone might come in.","What if we closed it?","They would have to knock."),
 ("Do you think the red roof works?","It could stand out against a blue sky.","Just thinking. Don't paint it.",""),
 ("I have a question about a story.","Go ahead.","How does it end?","Which story do you mean?"),
 ("I'd like you to listen.","I'm listening.","Give me a moment. Say nothing.",""),
 ("How do we get there?","Where would you like to go?","To the park.","Where are we starting from?"),
 ("Is it all right if I change my mind?","Of course.","Wait until I decide.",""),
 ("I'm thinking of a new story.","What are you thinking about?","Let's just talk about a boy who can fly.","Where would he go first?"),
 ("Could you help me?","I'll try. What do you need?","I forgot somebody's name.","Who are you trying to remember?"))

WRITE=(
 "Make up a story about {}.","Write me a little tale about {}.","Can you tell a story about {}?",
 "I'd like a story about {}.","Please write a new story about {}.","Tell me something funny about {}.")


def turn(r,names,post,index):
    if index%2:
        a,b,c,d=r.choice(TALK)
        return [post(a,b,1),post(c,d,1 if d else 0)]
    theme,story,q,a=r.choice(TALES)
    return [post(r.choice(WRITE).format(theme),story.format(x=r.choice(names)),2),post(q,a,6)]
