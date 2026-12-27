"""Authored story lessons. Placeholders and event spans are training data only.

Both versions of a pair use the same scene, story, child and sequencing.
The only change in the answer is who acts. No renderer here is used to answer
the evaluation requests. Sentence and longer span overlap are measurable.
"""
import re
from typing import NamedTuple


class Frame(NamedTuple):
    opening: str
    trouble: str
    middle: str
    return_to: str
    ending: str


FRAMES = (
    Frame(
        "{kid} kept a museum in a biscuit tin. In it were a red feather, a marble the colour of the sea and a very old piece of string with seven knots in it. Each one had a story. There was room for just one more.",
        "That morning the lid of the tin kept coming loose. Every few minutes the little collector had to stop and count the treasures. It was during one of these stops that a cry went up.",
        "Everyone in the crowd seemed to know just what to do. It was curious how many of them went very quiet when asked to try it. {kid} climbed onto a low wall. From up there two people at the back were easy to see.",
        "A man in a large hat offered a penny for a souvenir. The child almost took it, then thought about the little museum. Would a penny tell the story? It would look just like the penny that had bought yesterday's bun.",
        "At home that night, {kid} put a little square of empty paper in the tin. 'What's that?' asked a visitor. The child took a great breath. Here was a chance to tell the whole adventure from the beginning.",
    ),
    Frame(
        "{kid} was very nearly late for the first day of being a detective. The job had no pay and the office was the space under a table. Even so, a detective had to keep proper hours.",
        "A little before noon a visitor arrived. On the table went a sheet of paper folded small enough to hide in a shoe. Inside, in letters quite a bit larger than necessary, was the first case.",
        "There were three good questions to ask. What had happened? Who had seen it? And why had the dog followed everyone out of the house? The last one was easy. Someone had put a sausage in a coat pocket.",
        "The visitor wanted a full report. {kid} drew a map with a cross for each place where someone had stood. Then came a line for what each person had tried. One line on that page was longer than all the others.",
        "Under the table the little detective filed the report in an old hat. On the front it said 'Case One'. On the back, in much smaller letters, {kid} had written 'Find out who ate the sausage'.",
    ),
    Frame(
        "{kid} had never won a race. Every time the children ran to the old bridge, something interesting turned up on the way. Once it was a beetle carrying a seed three times its size. Once it was a pair of purple shoes.",
        "Today there was a real prize, a little cake with a cherry in the middle. The runners set off at a shout. For the first few minutes the cake seemed close enough to smell. Then came a second shout.",
        "The runners in front kept going. They had heard only the first call. {kid} took two more steps and stopped so suddenly that a very small runner ran straight into the back of a very surprised friend.",
        "By the time the two children reached the bridge the cake was gone. All that remained was a ring of crumbs on the plate. The winner had kept the cherry, though, and wanted very badly to hear what had happened.",
        "On the way home {kid} found a cherry stone in a pocket and planted it by the road. If a tree grew there, the next race would be even harder to finish on time.",
    ),
    Frame(
        "{kid} could make a tune out of almost anything. The tap in the kitchen played three quick notes in the morning. A loose stone on the path made a deep humming sound. Even the cat knew when to come in.",
        "On the day of the concert there was a gap in the music. The first part was all about setting out. The last was about coming home. Nothing interesting seemed to happen in the middle. Then a visitor ran up.",
        "It was hard to hear a single voice above the noise. {kid} tapped twice on a nearby wall. A friend took up the beat with both hands. One by one people stopped talking to listen for what came next.",
        "On the walk back the little musician tried the new tune. Two quick notes for the moment of surprise. A long low one for the wait. Then a little dance so fast that two feet were hardly enough to keep up.",
        "That evening {kid} played the middle first. Nobody in the room seemed to mind. When it was over, the whole audience tapped twice and waited. The little musician grinned and began again.",
    ),
    Frame(
        "{kid} had promised to bring home a story by supper. A younger brother had a cold and wanted one that nobody in the world had ever heard. This was a tall order in a place where everyone knew everybody else.",
        "A trip to the shop produced only the old tale of the pig and the boots. The baker offered a nice one about a mouse, but the sick boy had made it up himself. Near the corner a stranger called for help.",
        "For a moment it looked like a story with a very short and unhappy ending. The stranger was already looking down at the ground. {kid} asked for a minute to think and went to speak to two people in the crowd.",
        "At supper the little boy sat up against his pillows and asked what the hero had looked like. {kid} could remember a bit of dust on a sleeve and the way a hand had trembled just before the hardest part.",
        "The boy thought for a while. 'I like the bit where you waited,' he said at last. 'Tell it again, only this time wait a little longer.' So {kid} took a deep breath and did.",
    ),
    Frame(
        "{kid} owned half a newspaper. A cousin owned the other half and all the ink. They printed one copy every Friday and passed it from house to house until it came back with little comments in the margins.",
        "By midday on Thursday the only news was that a chicken had laid an egg in a boot. The cousin was trying to draw the boot when a message came in. There was a much bigger story waiting outside.",
        "One witness tried to explain everything at once. Two more tried to explain why the first witness had it all wrong. {kid} put the notebook away for a moment to see what was really happening.",
        "The cousins sat up late that night to get the details right. There was room for a picture at the top if they made the title small. Nobody wanted to leave out the little bit at the end about the chicken.",
        "When the paper finally came back, {kid} found a new message under the picture. 'Please print another copy. This is going on my wall.' The two young owners decided to double the price to two smiles.",
    ),
)

DETAIL = (
    "At first the only reply was a shake of the head. Then someone stepped aside to make a little space.",
    "There was a pause long enough for a leaf to turn three times on its way to the ground.",
    "A small boy at the front put his hands over his eyes but left a space between his fingers.",
    "The wind had died down. From some way off came the sound of a cup being set down on a plate.",
    "Two people began to talk at once. Each gave the other a polite little bow and waited.",
    "A sparrow landed on a shoulder and flew away again before anyone had time to be surprised.",
    "For a few seconds the only movement was a shoelace blowing in the breeze.",
    "Even the old woman with the very loud laugh stopped to see what would happen.",
)

EARLY = (
    "Someone had already tried the {bad}. It had failed at the very first attempt. Perhaps there was another way.",
    "The {bad} looked fine from a distance. Up close the damage was plain enough for a child to see.",
    "It was a pity about the {bad}. A week ago it would have done the job perfectly.",
    "A cry of 'Try the {bad}!' brought a sad answer. It had been out of order since last winter.",
)
SPEECH = (
    "'What can I do?' asked {kid}. 'Tell me if it starts to slip,' said {worker}. That seemed a very important job indeed.",
    "'Do we get a second try?' whispered {kid}. 'We had better make this one count,' came the answer.",
    "'Just a moment,' said {kid}. 'Can everybody at the back see?' For once the tall people moved to the side.",
    "'I can hold that for you,' said {kid}, and for a moment there were two pairs of hands at work.",
    "'Wait for my signal,' said {worker}. {kid} nodded. There was a curious feeling somewhere between fear and delight.",
    "'How soon will we know?' asked {kid}. 'Listen,' said {worker}, with a finger held up to one ear.",
)
AFTER = (
    "Someone began to clap, then looked around in surprise when the rest of the crowd joined in.",
    "It took a moment for anyone to believe it. Then all the questions came at once.",
    "For a little while everyone tried to be the first to say thank you. It was quite a noise.",
    "The best part was the look on the face of the person who had said it was impossible.",
    "There was a little cheer from the back. It grew louder as the news reached the people outside.",
    "A friend offered to take all the credit. It was such a bad joke that even the friend had to laugh.",
)
EXTRA = (
    "Years later, one person would remember a rainy day and another a blue sky. On the really important point the two accounts agreed.",
    "One small thing about the day would stay in everyone's mind. Help had come from the very edge of the crowd.",
    "By the following morning the news had reached the next town. In that version there were at least two more dogs.",
    "Most of the crowd had been in a hurry to get somewhere else. Now almost everyone had time to stay for a little talk.",
    "No two people told quite the same tale afterwards. Some made the wait seem much longer than it was.",
)
USE = ("used", "took", "picked up", "brought out", "reached for", "got out")
VERBS = "used took picked brought reached got held grabbed lifted tried"
BRIEF = (
    "The trouble was simple enough to describe. {subject}.",
    "'{subject},' said a voice in the crowd.",
    "The message was a short one. {subject}.",
    "One sentence told the whole sad tale. {subject}.",
)


def render(rng, scene, kid, worker, frame):
    """Return whole sentences and supervised emphasis spans. All choices drawn before formatting."""
    subject, tool, bad, act, result, effect = scene
    fields = dict(kid=kid, worker=worker, subject=subject, tool=tool, bad=bad,
                  effect=effect, capital=effect.capitalize())
    f = FRAMES[frame]
    a = rng.choice
    verb = a(USE)
    turn = "{worker} " + verb + " the {tool} " + act + "."
    outcome = result + "."
    setup = [f.opening, f.trouble, a(BRIEF), f.middle]
    beats = [a(EARLY), a(DETAIL), a(SPEECH)]
    setup += beats
    ending = [a(AFTER), f.return_to, f.ending]
    if rng.randrange(3) == 0:
        ending.insert(1, a(EXTRA))
    if rng.randrange(2):
        # Change the pause, preserving speech and actions in natural order.
        setup[4:6] = reversed(setup[4:6])
    paragraphs = [
        " ".join(setup[:2]), " ".join(setup[2:4]), " ".join(setup[4:]),
        turn + " " + outcome, " ".join(ending[:2]), " ".join(ending[2:])]
    s = "\n\n".join(paragraphs).format(**fields)
    extras = list(EXTRA)
    rng.shuffle(extras)
    while len(re.findall("[A-Za-z]+", s)) < 301:
        line = extras.pop()
        if line not in s:
            paragraphs.insert(5, line)
            s = "\n\n".join(paragraphs).format(**fields)
    ask = turn.format(**fields)
    assert s.startswith(kid + " ") and ask + " " + outcome in s
    assert len(re.findall("[A-Za-z]+", s)) >= 300
    return s, ask + " " + outcome
