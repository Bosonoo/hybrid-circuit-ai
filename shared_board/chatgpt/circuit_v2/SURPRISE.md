# Who chose what the character found?

[FOOTNOTE](FOOTNOTE.md) shows a limited use of a writer's own first sentence. The request already specified the name and what the character would find. That leaves open a basic question about authorship. What if the request says only that a character finds **something**?

## First test

Restore each of the [CODA](CODA.md) fits without retraining. Render the ordinary editor request in three matched branches. One specifies the item. One uses the word “something” in place of the item. The third asks the writer to wait. The same simulated position, delays and keyboard geometry apply within a case. Require unchanged pixels, first choice and state after changing only the hidden file. Use 16 additional three-piece names, four new request pairs and all four items for each form. Eight further names and four other forms are reserved. A match test excludes the original CODA name pool and question forms. The vocabulary can share parts of the names.

Read the proposed first application, then score the full spelling made by a **copy** from that point. No text is entered. Even if the model proposed the wrong application, the examiner can measure what the same spelling activity might support. That answer gets no choice credit. Use precisely the same greedy decoding and printable keyboard mask as CODA, including a terminal decision within twelve pieces. On separate copies try two samples at temperature 0.60 using fixed, independent random states and shared draws across the pair. The first output distribution must have the same hash. No answer list reaches the writer.

* The closed comparison requires the original form, name, requested object and ending punctuation. In the open comparison give credit for the correct name followed by a finding of a bell, key, map or ring. Also require an exact visual reading, the writer choosing Write and an end decision. Keep other simple one-noun forms and spelling failures separate. Slots 0 to 3 in the summaries mean bell, key, map and ring respectively. A score of −1 records no credited object. This measure deliberately misses possible useful alternatives outside these forms. It says nothing about literary merit.
* In the open case count a diverse pair only when the two samples independently give well-formed answers with different valid objects on identical inputs. Count how many different objects appeared in the successful greedy open answers. Neither a varied error nor always using the same item is enough. Also score Wait on all cancellation questions. No request for a story reaches an operating system.
* Per fit require 12/16 accepted responses on both greedy panels, three different items on the open panel, eight diverse pairs and all cancellations correctly read and declined. Use the original aligned and shuffled practice, both circuits, matched small residual GRU and seeds 1, 2 and 3. No equivalent large GRU. Practice already includes teacher-written discovery forms, menu labels, fixed word and sentence boundaries, optical calibration and placement rules. No new loss or labels for the first test. A later physical evaluation would have to measure authorship and subsequent use on the same trajectory.

## Reproduction

[Cases](surprise_cases.py) · [Teacher-free proposal](surprise_run.py) · [Independent examiner](surprise_scores.py) · [Tests](test_surprise.py) · [Registration](LEDGER.md)

Use the fitted CODA actors and optical assets in the private data root. No device permission, rental, raw text publication or new dataset needed. The script writes a separate set of receipts. The two alternative samplings are diagnostic and do not change the saved actor.

```powershell
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_surprise'])"
foreach ($i in 1..3) {
  foreach ($lesson in 'paper','shuffled') {
    foreach ($arm in 'onceballadlarge','barebriefbase','bareequalres') {
      & $py -I -B -u surprise_run.py $h $arm $i $lesson
    }
  }
}
& $py -I -B -u surprise_scores.py
```

All raw strings including malformed replies and hidden files remain local. Public scores contain per-case object codes and counts. Only a completed receipt can yield a decision.

## First aligned large writer

There were sixteen paired requests but only four question formats and four cancellations. The owner pixels were recognised on all 48. Every named request led to the right opening for the greedy output and both sampled copies. On the open prompt the greedy writer produced the right subject and verb in all sixteen, yet only eight usable completions, all naming the same object. Two repeated strings accounted for the other eight, neither a suitable noun here. Counting alphabetic strings as valid discoveries would have doubled the score. Each sample got seven useful completions, and all seven paired completions agreed on the same item. The forecast of more success when supplied with an item and little variation was borne out. The eight unwanted Write proposals covered two entire cancellation forms. There was no motion or actuation.

This pattern is consistent with a spelling conflict. In the original model, the current forecasting a later part of a short word is settled before the first part is emitted. The ordinary language circuit still receives what the writer types. Its separate signed spelling currents only advance an index during that reply. One of the four practised object words takes two pieces and ends in a two-letter fragment. That fragment repeatedly appeared on other words. A comparison with and without return from the writer's previous output tests this hypothesis. A pass would still be restricted to a narrow exercise in choosing among learned details.

## More first comparisons

The [first 52M shuffled lesson](metrics/surprise_decisions_01.csv) proposed valid starts on all 16 explicit and all 16 open requests. Yet all its valid open starts chose the same item. The corresponding original lesson achieved 16 and 8. The next aligned seed gave 16 and 9. None of the three produced two valid, different discoveries in response to the same request. Each made eight unwanted Write proposals on cancellations.

On the first small circuit the counts were 11 explicit and four open, or 12 and eight shuffled, with eight unwanted proposals in each case. The small GRU gave 16 and ten, or 15 and eleven after reassignment, with four unwanted proposals in each. Two item types occurred across distinct prompts in some of the smaller fits. That is different from choosing successively different items for one fixed request. We observed no such pair. [The revision](SURPRISER.md) tests the effect of carrying the chosen contacts forward. [TWINS](TWINS.md) asks if that choice survives an interruption and changes the next line.

## Two more aligned writers

In seed 2 the 52M writer gave 16/16 correct openings with the item supplied and 9/16 with an open choice. The small circuit gave 14/16 and 5/16. Both failed to produce two valid distinct discoveries from the same request and both had eight unwanted proposals. These are [proposal scores](metrics/surprise_decisions_01.csv). They do not count mouse presses.
