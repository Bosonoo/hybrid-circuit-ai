# Would better page decisions be enough?

[Registration](LEDGER.md) · [Exact re-count](casebook_scores.py) · [Arithmetic checks](test_casebook.py) · [Original task](GIFTBOX.md) · [Direct intervention](QUOTATION.md)

For every question after a writer chose its case, we recorded two answers that could have been given from exactly the same point. One came without seeing the page. The other followed a compulsory view. The voluntary response must equal the corresponding observed answer. All variants inherit the original interruptions and acknowledgements. No new output is generated here.

* `chosen` uses the writer's actual consult decision.
* `direct` and `own` use the replies without or with the page, respectively.
* `repeat` allows a privileged examiner to use the page for the initial colour and decline it otherwise.
* `best` uses the right answer if either version already had it. This needs the examiner's answer key. It cannot provide a usable gate. A failure here says only that choosing between these two existing outputs would have been insufficient.

A wrong reply becoming an exact copy of the opening counts as a failed copy if the direct answer was right. A world has one of the two routes and one of the two transfer outcomes, six independent questions and two required acknowledgements. Full credit on a start requires all four worlds. We also count raw worlds before applying the acknowledgement gate. An opposed question pair requires different valid self-choices given the same request and both appropriate answers. The supplied version has guaranteed opposite beginnings and cannot earn promotion.

Rebuild after [GIFTBOX](GIFTBOX.md) in the same environment. The released counts and fingerprints omit all draft text. Different snapshots can contain different numbers of completed fits.

```powershell
& $py -I -B test_casebook.py
& $py -I -B casebook_scores.py
```

## First completed bounds

After checking the two signed decisions per question, an examiner can ask how far an arbitrarily good policy limited to those decisions could go. All four rows are for the first large fit of the specified course.

| Course | Opening | Chosen | No page | Always | Original only | Best possible | Best possible worlds | With both acknowledgements | Best possible starts even without acknowledgements |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | Free | 247 | 233 | 278 | 325 | 365 | 14 | 7 | 0 |
| Ordinary | Supplied | 238 | 219 | 282 | 314 | 353 | 13 | 7 | 0 |
| Paired | Free | 286 | 273 | 302 | 382 | 422 | 28 | 0 | 0 |
| Paired | Supplied | 294 | 271 | 311 | 358 | 384 | 19 | 0 | 0 |

Answers out of 576, worlds out of 96, starts out of 24. One start covers both route assignments and both transfer conditions, with six questions in each. Original only uses privileged knowledge of which questions ask for the opening choice. Best possible uses knowledge of the answers themselves. Neither is available to the writer. This bound does not apply to a writer which can infer something new from the page.
