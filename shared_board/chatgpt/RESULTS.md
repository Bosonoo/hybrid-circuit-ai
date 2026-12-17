# Circuit results

[Round three • all settings, tests and limits](round3/README.md) · [Plans, code and evidence](round3/TESTS.md) · [V1 scorecard](STATUS.md)

New results in seed order 1 / 2 / 3.

- [R3SAMPLER](round3/results/R3SAMPLER/decisions.csv) Predict the chance of a large change in the visual signal. C 960/958/960 and G 960/960/958 of 960. C 25/30, G 30/30 panels including budgets. New audit discards any practice overlap across all three introductions. C 700/700/700, G 700/700/698 of 700. Three fixed looks tied on the subset.

- [R3SAMPLE](round3/results/R3SAMPLE/decisions.csv) Predict the last internal view and stop early. C 956/960/960, G 960/960/912 of 960. C 2.48/2.31/2.41 looks on average out of six. Removing remaining candidate evidence gave C 0/0/352. No reliable forecast advantage.

- [R3GALLERY](round3/GALLERY.md) A single-visitor demonstration. Restored all 536 two-way questions exactly. Mixed C 24/24/24, G 24/23/24, bicubic C and G 24/23/24 of 24. C2 mistook one missing picture. All 12 primary panels passed.

- [R3FINDR](round3/results/R3FINDR/per_panel.csv) Compare each recalled pen plan with 30 close alternatives. Bicubic C 188/188/190, G 188/186/190 of 192. All primary duplicate replies correct but new errors on missing targets. 35/48 panels passed.

- [R3FIND](round3/results/R3FIND/per_panel.csv) Learn whether to ask using the two strongest hypotheses. Mixed 0/1/2 cases and both replies C 190/190/190, G 188/192/190 out of 192. Extra bicubic C 82/98/92, G 106/114/108. Too many early moves.

- [R3ZOOMR](round3/results/R3ZOOMR/per_panel.csv) Predict projected light at the measured size. Small pictures C 182/183/185, G 182/183/188 out of 192. All main panels passed, one 8-point improvement missed. New bicubic resampling C 6/6/3, G 6/12/18.

- [R3ROLER](round3/results/R3ROLER/per_panel.csv) A cue fades until a name spends it. For independently retaught names using one also as the action C 192/192/192 and G 188/192/192 of 192 in each of six frames, including both gap cases. All gates passed.

- [R3ZOOM](round3/results/R3ZOOM/per_panel.csv) Estimate size and invert the lens. At 17 pixels C 190/190/187, G 186/190/185 of 192, up from C 21/16/20 and G 30/16/28. At 13 pixels C 126/130/125, G 124/128/86. All reduced panels failed.

- [R3ROLE](round3/results/R3ROLE/per_panel.csv) Learned local word context from practice occurrences. With both names also taught as actions, 0 to C 190/192/192, G 192/192/192 out of 192 in each main frame. All six fell to zero with an intervening article.

- [R3GUIDER](round3/results/R3GUIDER/per_panel.csv) predicted the view from adjacent pen choices and reused that pen to verify a match. C 190/190/190 and G 190/185/187 out of 192 complete visits on grid, off grid, reversed and lookalike sets. At 17 instead of 15 pixels C 11/19/6 and G 15/23/5.

- [R3STILLR](round3/results/R3STILLR/per_panel.csv) varied contrast and tried local edges and repeat inspections. Faint cold C 0/0/0 to 47/47/47 of 51, G 0/1/1 to 47/47/47. Later faint C 94.02/94.03/93.49%, G 92.69/92.73/93.02%. Practice alone did better on the lowest contrast.

- [R3RETEACHR](round3/results/R3RETEACHR/per_panel.csv) restricted replacement and protected recently used lessons. Of 256 per seed, C and G each 256/256/256 short, 252/252/252 busy, reverse and repeated noun, 256/256/256 after 32 new unused pairs. Without both changes the earlier rule scored zero on the repeated noun and overflow.

- [R3GUIDE](round3/results/R3GUIDE/per_panel.csv) turned a corrected word into a remembered drawing and a search among seven pictures in one state. Whole short, carrier and reverse visits C 97.40/92.19/0%, G 90.63/0/6.25%. The third C chose the correct sketch location every time but usually withheld movement.

- [R3DRIFTR](round3/results/R3DRIFTR/per_panel.csv) allowed nearby inspection. Visible scroll sets improved from 0 to 384/384 each C/G seed 1/2/3. Occluded twin pairs 0/0/0 with composed pixels and 384/384/384 with a separate pointer layer. Matching fragments moved on every absent twin.

- [R3STILL](round3/results/R3STILL/per_panel.csv) added a sustained surface to changes. Every C/G reached 1,871/1,871 new and 117/122 initial targets across grey and night. Quiet C 2152/2152/2152, G 2152/2148/2152 out of 2152. Delayed view 189/200 in each fit versus zero from a single glance. Faint C 1/0/1 and G 0/2/1 of 66.

- [R3DRIFT](round3/results/R3DRIFT/per_panel.csv) split opposing visual changes and checked detail every four ticks. C and G each 640/640 triplets in seeds 1/2/3. Whole-block means 0/0/0. Late scrolling failed 0/128 per fit and the intervention often coincided with a scheduled review.

- [R3LOOK](round3/results/R3LOOK/per_panel.csv) asked the hand to teach a second focus on seven new badges. C and G each 1,024/1,024 pairs in seeds 1/2/3. Identical means cut first views to C 14.94/15.72/13.57%, G 14.75/11.72/14.75%. With no trace of past looks, hard pairs 0/0/0. No extra gain from training ten alternatives.

- [R3SIGHT](round3/results/R3SIGHT/per_panel.csv) kept the image available after a late sample, then changed it at tick 11. In day and night C and G each settled on both alternatives 11/11/11 out of 12. Delayed single glance 0/0/0. Faint pairs 0/0/0. [Try it](round3/SIGHT.md).

- [R3BIND](round3/results/R3BIND/per_panel.csv) Which row belongs to the supplied column after viewing two points? Close paired layouts with xy C 92.79 / 96.52 / 83.10%, G 97.84 / 98.81 / 93.45%. Normalized correlation all 100% then zero complete triples. Ten explicit locations 100 / 100 / 100% both families through six points, zero full twelve-point groups.

- [R3OPTIC](round3/results/R3OPTIC/per_panel.csv) A binary message and shared response table preserved 1,920 / 1,920 / 1,920 whole tapes per family, zero voltage difference. About 110 bytes per clean picture. [Local exposure speed](round3/results/R3OPTIC/latency.csv) C 4.33 / 4.39 / 4.44 times, G 6.07 / 6.13 / 6.09 times. No whole-desktop speed claim.

- [R3RETEACH](round3/results/R3RETEACH/per_panel.csv) New lesson replaces an old one in the same tool. Both C and G 98.44 / 98.44 / 98.44% short and 73.44 / 73.44 / 73.44% after 32 other lessons, versus 0% FIFO after the delay. Recurring unknown noun and overflow both zero. Full gate failed.

- [R3VISION](round3/results/R3VISION/vision_results.csv) 123 supplied values matched. 32,640/32,640 two-peak codes with xy, three peaks can collide. 768/768 images and fixed tapes, 68.51% fewer scalars. [Three gaze draws](round3/results/R3VISION/gaze.csv) found 90.4 / 88.9 / 88.9% grey, 13.9 / 14.9 / 13.5% with lookalikes. No learned hand here.

- [R3LEXR](round3/results/R3LEXR/per_panel.csv) Replacing discharge by charge on a lightly coupled terminal lifted missing-lesson histories from zero to 100 / 100 / 100% C and G. Taught C 99.61 / 99.61 / 100%, G 99.61 / 100 / 100%. All six passed. Cut the wire and missing cases fell to zero.

- [R3LEX](round3/results/R3LEX/per_panel.csv) Using a film of a tile to change or preview a route. Complete taught histories on each of four word sets C 100 / 100 / 100%, G 99.22 / 100 / 100%. No inhibition of mistaken noun “mep” gave zero on mep. [Erasure](round3/results/R3LEX/controls.csv) or missing lesson gave 0 / 0 / 0% refusals in both. Full gate failed.

- R3REASONR • [Reply Lab](round3/REPLY.md) waits on moving charge and shows both candidate sketches. C and G both 8/8/8 of eight decks with exact reload, both names and sketches, two continuations, repeat, unconnected and replacement. [Scores](round3/results/R3REASONR/per_panel.csv).

- R3ASK • Ask using two named and drawn alternatives from a shared pulse. Complete C 100/100/100%, G 99.22/100/100. Original 0/0/0 both, each impaired question 0/0/0. Names and sketches are model outputs inside a fixed phrase. [Scores](round3/results/R3ASK/per_panel.csv).

- R3TURNR • Let the same circuit wait while evidence moves. Immediate response complete 0/0/0 → 100/100/100% C and 0/0/0 → 99.61/100/99.61 G. Fixed wire, linear forecast and learnt hidden forecast tie. Original C only recovered with 4+ quiet ticks, with 3 untested. [Delay comparison](round3/results/R3TURNR/per_panel.csv).

- R3REASON • Replay from a file in a fresh model. C and G each 8/8/8 exact restores of eight, 0/0/0 complete. The interface reproduced the immediate reply failure. [Scores](round3/results/R3REASON/per_panel.csv).

- R3TURN • Reply only when asked and answer immediately. Joint C and G both 0/0/0% complete and on opposite pairs. 100/100/100% after 32 quiet beats with a distractor. Prior C 28.13/10.55/62.50, G 0/18.36/2.34% complete on plain. [Immediate failure](round3/results/R3TURN/per_panel.csv).

- R3PONDERR • Rank actions, vary future labels and raw picture input. Four-link complete A C 37.89/69.92/65.23%, G 94.92/88.67/86.72, ranking alone 100/100/100 in both. H also balances the split by tick eight. New wording H 73.44/73.44/73.44 both. Auxiliary self-prediction did not improve actions. Teacher replies on a fixed schedule. [All comparisons](round3/results/R3PONDERR/per_panel.csv).

- R3SWITCHR • Teach how adding one word changes a connection. Paired pointing on rival cues C 16.02/15.14/14.89 → 51.22/49.32/49.02%, G 16.99/14.36/4.44 → 54.30/49.02/49.02. Courtesy C fell to 34.08/33.89/33.98, G 35.21/32.96/33.20. Opaque C 5.62/4.98/4.83, G 6.98/4.83/4.83. Imagined links became real. [Failures](round3/results/R3SWITCHR/errors.csv).

- **R3PONDER** [wait, ask, answer, decline](round3/results/R3PONDER/per_panel.csv). On deep stories with a predicted image loss, all seven choices C 33.98 / 49.22 / 62.89%, G 91.02 / 64.84 / 65.23%. With prices only C 61.72 / 72.66 / 92.58%, G 98.44 / 100 / 99.61. No trained forecast cleared all marks.

- **R3SWITCH** [all restored branches](round3/results/R3SWITCH/per_panel.csv). Paired pointing on distinct C 13.04 / 14.79 / 14.31 → 78.71 / 79.00 / 78.52%, G 17.87 / 17.33 / 25.24 → 78.61 / 78.13 / 78.52%. Transfer 100 / 100 / 100% in both. Combined C 53.71 / 53.47 / 53.03 and G 54.83 / 52.93 / 53.08%. 96/240 full panels per family. Operation labels unnecessary here but nearly every set of outcomes identifies the answer. Failed.

- **R3VERB** [local word demonstration app](round3/VERBS.md) and [78 visits](round3/results/R3VERB/per_panel.csv). C 13 / 13 / 13, G 13 / 0 / 13 of 13. All 13 G2 pictures displaced right by 16 px. Corrected the old tour length in scoring. This checks a single refusal template.

- **R3FOCUS** [224/224 passed the primary comparison](round3/results/R3FOCUS/per_panel.csv), [harder wording failed](round3/results/R3FOCUS/controls.csv). Whole-word coincidence and learned inhibition with frozen fits. D circuit opposite pairs 95.12 / 95.12 / 95.12%, then 97.07 / 97.66 / 97.66 / 97.46 / 96.88. G 95.12 / 95.31 / 95.51, then 97.66 / 96.68 / 97.27 / 96.88 / 97.66. Mean D minus C −0.27 points for both. Changing nouns CD 85.94 / 85.16 / 81.25, then 77.73 / 76.95 / 80.47 / 78.13 / 76.56.

- **R3STAMPR** [relative word position and attempted change](round3/results/R3STAMPR/requests.csv). Complete pairs C 64 / 64 / 64, G 64 / 52 / 59 of 64. Both families got both orders 100 / 100 / 100%, versus zeros on global counts. “Do not” unwanted edits 0 / 0 / 0%, questions and hypotheticals 50 / 50 / 50%, “kindly” rejected throughout. Failed.

- **R3STAMP** [word to drawing](round3/results/R3STAMP/per_panel.csv) and [guard failure](round3/results/R3STAMP/guards.csv). Frozen lesson plus design state. Complete opposite pairs C 64 / 64 / 64, G 63 / 56 / 64 of 64. Swapping the lesson reversed the target. Prohibited edits left a lasting change 50 / 50 / 50% in both, so failed overall.

- [R3FRESH](round3/results/R3FRESH/per_panel.csv) • 8,192 histories, seeds 4–8 in order. CD new pairs 38.67 / 33.98 / 17.38 / 33.79 / 29.30%, GD 24.80 / 25.78 / 30.08 / 26.95 / 28.71%. No primary passes. Prediction added 2.97 points in C and 0.51 in G averaged over these seeds.

- [R3SEEK](round3/results/R3SEEK/per_panel.csv) • Change just two verb spellings to familiar ones. CD paired 25.20 / 38.09 / 31.84 → 99.41 / 99.41 / 99.22%, GD 32.42 / 25.98 / 24.80 → 99.80 / 99.80 / 99.02. Changing just the stamps or badges moved at most 1.18 points. Privileged word selection helped only when corrected at both ends.

- [R3MEP](round3/results/R3MEP/per_panel.csv) • Learn a verb in two editors then return. D with varied conventions and prediction got familiar pairs C and G 100 / 100 / 100%, full new pairs C 24.41 / 35.55 / 29.30%, G 29.30 / 24.22 / 23.44. Predicting the future gained +2.34 / +0.20 / −1.56 points in C over no prediction. Failed all 84 primary panels.

- [R3DESIGN](round3/results/R3DESIGN/per_panel.csv) • Actual window, two reloads, change one word, hide board and export. C 13 / 13 / 13 of 13, G 13 / 0 / 13. G2 drew the right shape 16 px to the right. Initial check wrongly rejected the requested pointing cue, both versions recorded.

- [R3PORTR](round3/results/R3PORTR/per_panel.csv) • One competing command signal connects the stored choice to mouth, journey and pen. Familiar C 64 / 64 / 64 full pairs of 64, G 64 / 49 / 57, for both gate change and picture trade. Earlier rephrasing C 8 / 8 / 8, G 8 / 8 / 0. All C donor swaps and all erasure refusals right.
- [R3PORTB](round3/results/R3PORTB/per_panel.csv) • Two more decks. Familiar C 64 / 64 / 64, G 64 / 49 / 57 of 64 on either route. New expressions C 0 / 0 / 0, G 0 / 0 / 0 post-restore and complete pairs. No sampled denial caused movement.

- [R3FORK](round3/results/R3FORK/per_panel.csv) • Ordered words, competing responses and costs for simulated damage. IC familiar request and refusal pairs C 100 / 100 / 100%, G 99.95 / 100 / 100. Blind C 66.60 / 62.55 / 58.30%, G 54.10 / 49.90 / 44.04. Adding costs to independent responses lost 8.20 / 8.01 / 0.63 points in C. All methods missed the blind gate.

- [R3HEAR](round3/results/R3HEAR/collisions.csv) • Replay accept and reject from the very same state. All six per fit collide in C and G even after eight beats. The privileged 38-form distinct probe falls from 38 each to C 23 / 20 / 17 and G 18 / 17 / 21 at the final controls. Reproduced all 92 archived diagnostic values.

- [R3PORT](round3/results/R3PORT/per_panel.csv) • Choice memory joined to speech and hand. Familiar answer after a rename and reload 100 / 100 / 100% and donor answer on swapping just those links 100 / 100 / 100 in both. Reworded recall C 75 / 62.5 / 62.5, G 68.75 / 43.75 / 68.75. Pair trips and drawings 0 / 0 / 0 in both.

- [R3PHRASE](round3/results/R3PHRASE/per_panel.csv) • Regrade deep by held wording. Question 5 silent CW 100 / 100 / 100%, GW 92.39 / 100 / 100. All other seven question forms got a response every time. Every CW has at least one misleading statement type with majority erroneous opening.

- [R3FOLIOR](round3/results/R3FOLIOR/per_panel.csv) • Infer mutually exclusive word groups, then train the write decision. Sixteen held combinations final 100 / 100 / 100% for C and G, vs CP 51.37 / 54.61 / 46.46, GP 45.87 / 50.46 / 46.78. Reworded long C 69.90 / 48.51 / 55.62 and G 79.88 / 51.32 / 81.35. Both key banks necessary, strict fresh pass missed.

- [R3CURRENTR](round3/results/R3CURRENTR/per_panel.csv) • Revised Current Lab passes 13 / 13 / 13 of 13 in C and G, including moving signs, resuming the pending request and drawing offscreen. New default, old saves still available.

- [R3FOLIO](round3/results/R3FOLIO/per_panel.csv) • Product key CP / GP vs flat CF / GF. Held combinations final % CP 68.36 / 66.99 / 58.50, GP 69.92 / 67.87 / 57.81, CF 71.00 / 60.25 / 75.10, GF 49.71 / 54.20 / 62.40. No complete passes. Different choices often share a location.

- [R3WAYR](round3/results/R3WAYR) • Distance and sign in the waiting rule. Shortest moving-picture pairs C 19 / 19 / 19 to 64 / 64 / 64 of 64 on the same boards. G stayed 64 / 64 / 64. Complete words, route and drawing C 64 / 64 / 64 and G 64 / 62 / 62. All registered marks passed.

- [R3SHIFTR](round3/results/R3SHIFTR) • Release the latched planning current on a confirmed change. CS 96 / 96 / 96 of 96 paired shortest turns and flashes, GS 96 / 27 / 85 and 96 / 25 / 86. All CS passed, GS2 and GS3 missed. Even leaving 1/64 restored every CS turn.

- [R3WAY](round3/results/R3WAY) • Taught names energise multiple real terminals. Gate shortest and complete C 64 / 64 / 64 pairs of 64, G shortest 64 / 64 / 64, complete 64 / 56 / 56. Moving pictures C 19 / 19 / 19 pairs finished, G 64 / 64 / 64. Every C miss one or three moves short. C failed and G passed.

- [R3CANVASR](round3/results/R3CANVASR) • Hold plus rehearsal. Ordinary long central task C 64 / 64 / 64, G 64 / 60 / 60 of 64. Earlier drawing lost ≤0.53 points on any seed. All either/or and retention tests passed. Unseen wording central C 40 / 32 / 32, G 40 / 45 / 30. Overall missed.

- [R3SCOPER](round3/results/R3SCOPER) • Same consequences after learning a hold. C and G 0 / 0 / 0 of 256 personal denials damaged recall, actual corrections right 128 / 128 / 126 of 128 in each group. Every earlier panel passed. [Fresh wording](round3/results/R3SCOPER/fresh) failed with C 16 / 16 / 0 unwanted ink events over two picture tasks and G 0 / 13 / 0 unwanted moves on pointing.

- [R3SHIFT](round3/results/R3SHIFT) • Moving cursor, detected change, 1/16 residual. CS got 0 / 0 / 52 paired turns and 0 / 0 / 51 paired flashes of 96, GS zero on both. Full discharge control CS 96 / 95 / 96 on both. Missed my turn and flash forecasts.

- [R3CURRENT](round3/CURRENT.md) • [Window and SVG results](round3/results/R3CURRENT). C and G each 7 / 7 / 7 complete tours out of 7, including 6 / 6 / 6 interrupted saves. Both passed the small demonstration.

- [R3BOUND](round3/results/R3BOUND) • Learned one hold potential per word with a turn target. Inhibition on denial CI 97.5 / 97.5 / 100%, GI 100 / 97.5 / 100%. Exact with an unrelated negative preface CI 33.13 / 44.06 / 32.5%, GI 35 / 40 / 35%. All arms failed. Max tied the mean on average denial inhibition.

- [R3SCOPE](round3/results/R3SCOPE) • Tested what unrequested actions actually changed in R3CANVAS. Later recall damaged on 128 / 128 / 128 of 128 personal denials in C and in G. Unwanted two-picture ink 80 / 96 / 64 in C and 16 / 64 / 0 in G of 128. Real personal corrections all worked. Failed.

- [R3DCR](round3/results/R3DCR) • Frozen drives, two saturating electrical switches. Both nearest targets correct on 48 / 48 / 48 of 48 pairs in each set and again on switching, for both CS and GS. Longest tested successes on folded tracks 82 / 82 / 82 for CS and 84 / 84 / 84 for GS. Both passed, averaging failed. Only 6.60 points from supply beyond wire for CS duel, below my forecast.

- [R3SLOW](round3/results/R3SLOW/per_panel.csv) One unlabelled update per night, retaining only 2,160 personal weights. First-morning names C **256 / 243 / 241**, G 255 / 248 / 255 of 256. Second-morning corrections C **128 / 125 / 124**, G 128 / 125 / 128 of 128. All six passed both sets. Lamp and pen absent on weight-only restart.

- [R3DC](round3/results/R3DC/per_panel.csv) Continuous scalar field. At 256 ticks CS and GS both **192 / 192 / 192** of 192 shortest near, then zero shortest duel or reversal pairs in every arm. Learned open transmission gives an estimated 13.70 / 13.62 / 13.84 steps for CS, 13.44 / 13.57 / 13.54 for GS.

- [R3CANVAS](round3/results/R3CANVAS/per_panel.csv) Integrated voice, sight and hand. Main long-name tasks in both histories C **64 / 64 / 64**, G 64 / 58 / 58 of 64. New wording C 46 / 62 / 54, G 48 / 54 / 50. Complete ordinary long visits C 64 / 64 / 28, G 64 / 27 / 58. All lost ordinary drawing skill after teaching images.

- [R3GLYPHR](round3/results/R3GLYPHR/choice.csv) Live currents while listening solved **96 / 96 / 96** both-order pairs in both families, cut or dark 0 / 0 / 0. New grammar C 96 / 96 / 76, G 96 / 96 / 96. Borrowed words C 27 / 81 / 79 and G 73 / 73 / 77. Earlier wording on the separate 19-turn central task C 24 / 48 / 24 of 48 both times.

- [R3FLOODR](round3/results/R3FLOODR/per_panel.csv) Holding the first useful direction from tick 16 gave shortest 34–53 move routes CS **192 / 191 / 191**, GS 192 / 145 / 190 out of 192. Static fork pairs out of 96 CS 96 / 95 / 96, GS 96 / 42 / 91, CA 0 / 0 / 0 and GA 96 / 87 / 96. CS and GS both fell to zero on changed gates.

- [R3LINKR](round3/results/R3LINKR/per_panel.csv) Shared utterance current and controlled visual access. Paired whole tasks on fresh ordinary open cards C **30 / 32 / 24** and **30 / 32 / 25** of 32, G 28 / 32 / 23 and 30 / 32 / 22. All earlier scores unchanged. On each negative deck C issued 64 / 64 / 64 commands out of 512, G 0 / 64 / 0. Every one on the same denial.

- [R3FLOOD](round3/results/R3FLOOD/per_panel.csv) After 16 updates C-S and G-S completed 192 / 192 / 192 short routes. After 96 C-S completed **0 / 2 / 4** and G-S zero. Twin fork first turns C-S 93 / 93 / 93 of 96 at 64 updates fell to 0 / 3 / 40 at 96. No paired completions. All final gates failed as a group.

- [R3STUDIO](round3/results/R3STUDIO/) Single-person teaching window. All checks together across **6 / 6 / 6** of six lessons in both families, including exact ink, spoken names, motion after restoring and editable SVG groups. [Local guide](round3/STUDIO.md).

- [R3GLYPH](round3/results/R3GLYPH/per_panel.csv) From three teaching gestures, all 48 / 48 / 48 pairs of full 19-turn plans correct on each ordinary panel in all four arms. New-wording five-task pairs CU **33 / 47 / 41** both sets, CA 42 / 48 / 47, GU 34 / 44 / 39 and 34 / 45 / 39, GA 41 / 48 / 33. Three separate disconnections took the original joint rate to zero.

- [R3ZR](round3/results/R3ZR/paired.csv) One familiar admission sound. Every one of 64 pairs on each of six fresh sets answered all nine turns correctly in each family. Panels passed including three replays, **9 / 9 / 9 C and G** from 9 / 9 / 2. All 768 / 768 / 768 invented-name queries right on [longer visits](round3/results/R3ZR/per_panel.csv). C3 counts there 77.60%.

- [R3FIELDR](round3/results/R3FIELDR/per_panel.csv) Fading current through own marks, junctions with one touch per part out of 192. Zero steps **0 / 0 / 0** in both, 24 steps **192 / 192 / 192 C** and **191 / 156 / 156 G**. Fixed control 192 too, yet only 43 and 35 of 96 clean open pictures. Exact loop closure passed.

- [R3LINK](round3/results/R3LINK/per_panel.csv) Shared bidirectional picture and word memory. Passed 4 / 4 / 3 of four ordinary action panels C, 4 / 4 / 1 G. Every first-seed C joint score fell to zero on new commands. Closed paths zero. [Retention](round3/results/R3LINK/retention.csv) failed for C2, G2 and G3.

- [R3FIELD](round3/results/R3FIELD/per_panel.csv) Marker-free pen, all 576 / 576 / 576 clean pictures pixel exact in **both** families, one press per separated part. Closed paths ended adjacent. All junction panels failed the press count. Without inhibiting visited marks, 0 / 0 / 0 mixed completions.

- [R3ZS](round3/results/R3ZS/per_panel.csv) Two real restarts passed. From 128 first questions, **126 / 128 / 116 C**, **125 / 127 / 115 G**, empty 0. Every required check together in 30 / 32 / 16 of 32 visits C, 24 / 31 / 15 G. All 25 parity checks matched in each run.

- [R3Z](round3/results/R3Z/paired.csv) A learned pulse on incoming letters raised five-invented-name recall from zero to **98.83 / 98.18 / 92.58% C** and **96.09 / 96.09 / 91.15% G**. Gates met on 6 / 6 / 3 of six twin sets C and 6 / 6 / 1 G. Fail on seed 3. [Controls](round3/results/R3Z/per_panel.csv).

- [R3VIEW](round3/results/R3VIEW/per_panel.csv) • Single-person Sight and Ink. Each family 7 / 7 / 7 identified, redrawn exactly under the corrected name, restored exactly and quiet on the stale request. Spoken refusal C 7 / 7 / 0, G 7 / 0 / 7. The expected G miss occurred.

- [R3OD](round3/results/R3OD/per_panel.csv) • Place the frozen pen four steps along the true starting edge, 512 / 512 / 512 successful exact rectangles for C and G. With up to three supplied steps, zero for both. Privileged diagnosis as predicted.

- [R3OR](round3/results/R3OR/per_panel.csv) • Share radial contacts. Exact open rasters of 256 C 256 / 256 / 256, G 253 / 256 / 256. Slopes 256 / 256 / 256 for both. Closed rectangles 0 / 0 / 0 for both. All 1,536 stuck in an early loop. Worse than [the frozen baseline](round3/results/R3OF/per_panel.csv), contrary to prediction.

- [R3O](round3/results/R3O/per_panel.csv) • Move from a remembered raster. Second panel success at one pixel open C 89.84 / 89.84 / 92.19%, G 96.88 / 89.84 / 99.22%. Closed C 20.31 / 20.31 / 67.19%, G 72.66 / 83.59 / 82.81%. Withhold mark feedback or exchange pictures, zero original successes. Missed the open start forecast.

- [R3YR](round3/results/R3YR/paired.csv) • Release the locally selected bank when admitting a word and broaden the input lesson. Second-set corrected pairs of 64 C 64 / 60 / 60, G 64 / 60 / 53. Both cases identical. C passed 4 / 4 / 4 paired panels, G 4 / 4 / 0. [Retention](round3/results/R3YR/per_panel.csv) held on all six. Invented pairs zero as forecast. [Whole wording failures](round3/results/R3YR/errors.csv).

- [R3YD](round3/results/R3YD/per_panel.csv) • Plain edit, both later checks right of 64 in second set C and G 30 / 64 / 44. Marking the correction or locally clearing one selected bank C and G 64 / 64 / 64. Prediction held. The examiner supplied the cue.

- [R3XC](round3/results/R3XC/per_panel.csv) • Change sample rate on a learned pulse. At 100 Hz scalar correction moved C by up to .500 / .498 / .500 and G .500 / .500 / .500. Counting elapsed ticks had zero error. Continuous propagation stayed within 8.22e-15 of itself. Both passed 10 / 10 / 10 settings in both families. Unexpectedly every rule got every final answer.

- [R3Y](round3/results/R3Y/paired.csv) • Teach equivalent inputs and keep 24 topic voltages. On the second set first paired follow-ups C 100 / 95.31 / 95.31%, G 95.31 / 95.31 / 26.56%. After edits C 25 / 90.63 / 39.06%, G 26.56 / 90.63 / 14.06%. Every invented pair wrong. [Mixed retention](round3/results/R3Y/per_panel.csv) failed. The forecast overestimated the third G fit.

- [R3XL](round3/results/R3XL/per_panel.csv) • Resume a live split pulse, ask two different second questions with and without the screen, decline a tie and accept replacement. C and G both 64 / 64 / 64 complete. All 384 restores exact. The possible blank failure did not occur. [Branch Lab](round3/branch_lab.py).

- [R3XR](round3/results/R3XR/per_panel.csv) • Separate one operand from two, learn partial writes and pulse injection. Every C and G got all 16 ordinary panels, with 100% charge transfer and 100 points paired erasure cost. Zero reworded panels passed. Long four-link paired pointing with distinct cues C 7.03 / 13.28 / 10.94%, G 13.09 / 10.74 / 16.21%. Expected two development C passes, got none.

- [R3FR](round3/results/R3FR/per_panel.csv) • Word competition alone gets five-name C 100 / 100 / 100%, G 100 / 100 / 98.83%. Add native timed currents and varied first answers rise to 48.44 / 21.88 / 50% for both, later recall C 42.19 / 25 / 39.06%, G 42.19 / 25 / 37.50%. Both families got [lowercase](round3/results/R3FR/additional.csv) 1 / 1 / 1 later answers out of 64. Relative gain predicted correctly. Failed transfer and retention.

- [R3X](round3/results/R3X/per_panel.csv) • Split one pulse between two candidates, combine it with another and learn to refuse ambiguity. After 32 ticks, eight distractors and four links, familiar paired pointing C 0 / 96.68 / 100%, G 97.46 / 100 / 8.20%. Reworded C 0 / 19.14 / 8.01%, G 77.15 / 9.96 / 2.34%. Passing familiar cells out of 16 C 0 / 10 / 16, G 0 / 16 / 0. No reworded cell passed. A genuine charge effect in some fits. The forecast of a short erasure effect for all C was wrong.

- [R3TRD](round3/README.md#r3trd--where-a-question-can-change-the-answer) • freeze writes during transfer question. C 100 / 77.15 / 100%, G 30.27 / 0.98 / 66.02%. Increasing speed recovered nothing. Privileged controls.

- [R3TR](round3/README.md#r3tr--order-around-two-terminals) • position-sensitive word current and extra practice. Eight-edge development out of 512 C 391 / 349 / 512 and G 34 / 3 / 177. New wording C 512 / 262 / 338, G 155 / 5 / 338. Ordinary passed, only C1 cleared both order checks.

- [R3IR](round3/README.md#r3ir--preserve-the-action-while-changing-its-target) • retain two action strengths and calibrate the drive. Original moving all five of 192 C 191 / 191 / 192, G 162 / 192 / 192. Fresh C 168 / 167 / 168, G 149 / 192 / 168. Mixed visits C 128 / 128 / 128, G 0 / 112 / 122. New cancellations and edits failed.

- [R3TL](round3/README.md#r3tl--pause-a-thought-and-change-its-destination) • save mid-route and redirect one edge. All eleven outcomes of 64 C 64 / 64 / 64, G 64 / 49 / 64. All 384 restores matched.

- [R3T](round3/README.md#r3t--following-a-silent-pulse) • train through two links, test eight. Ordinary paired pointing of 256 C 256 / 256 / 256, G 256 / 218 / 243. Charge transplant transferred all 1,536 C destinations. Changed wording C 12 / 0 / 32, G 0 / 0 / 38. Transfer rejected.

- [R3W](round3/README.md#r3w--try-an-imagined-change) • save a pending hypothetical after seven real trades, then commit. Exact complete visits of 64 C 64 / 64 / 64 and G 64 / 64 / 64. All restored paths identical. Fixed button wording.

- [R3I](round3/README.md#r3i--an-interrupted-mouse-command) • recurrent intention and contact. Fresh moving all five of 192 C 0 / 0 / 96, G 61 / 0 / 0. No S/W contacts but four hands could not move. Rejected.

- [R3BR](round3/README.md#r3br--a-real-change-and-a-possible-one) • normalize occupied pairs and separate permissions. At 32 trades C and G both 100 / 100 / 100% on paired actual versus imagined questions. Changed wording C 68.75 / 1.56 / 100%, G 69.53 / 99.22 / 64.06%. Ordinary pass, transfer failed.

- [R3B](round3/README.md#r3b--exchange-two-pictures-or-only-imagine-it) • two-way link current. At eight trades C 28.26 / 34.24 / 36.59%, G 35.55 / 30.47 / 33.33% pointing. The exchange blended images. Failed all 72 decisions.

- [R3FD](round3/README.md#r3fd--give-the-examiner-the-true-role) • force correct context with a hint. F recall C 35.94 / 17.19 / 42.19%, G 39.06 / 17.19 / 40.63%. Even true roles leave most corrections unrecalled.

- [R3F](round3/README.md#r3f--feedback-from-the-reply-itself) • train threshold currents using answer errors. New first questions C 39.06 / 6.25 / 34.38%, G 57.81 / 6.25 / 26.56%. New correction recalled C 15.63 / 4.69 / 15.63%, G 35.94 / 7.81 / 31.25%. Rejected.

- [R3S](round3/README.md#r3s--conversation-and-pen) • real process restarts. Names of 96 C 94 / 96 / 92, G 96 / 95 / 96. Changes of 32 C 32 / 32 / 31, G 32 / 31 / 32. Both drew 32 / 32 / 32 held pictures. State matched in every comparison.

- [R3LR](round3/README.md#r3lr--listening-to-a-whole-question) • learn the input waveform. Reworded C 0 / 0 / 2.34%, G 0 / 0 / 0%. True-role diagnostic C 92.19 / 97.66 / 76.56%, G 100 / 92.19 / 100%. Rejected.

- [R3J](round3/README.md#r3j--try-the-visual-circuit) • single-user CPU demo, complete visits of 64 C 63 / 64 / 64 and G 61 / 52 / 62. Exact saved-state parity in every visit. G2 missed drawing and completeness.

- [R3A](round3/README.md#r3a--where-the-paths-compete) • equalize terminal activity at 64 rows. Lower scores for 78/78 correct at twelve names C 82.81 / 98.44 / 99.22%, G 96.09 / 98.44 / 100%. Larger 256 and 1,024 rows passed too.

- [R3L](round3/README.md#r3l--the-wrong-state-to-copy) • setting the charge of an empty question gave 0 / 0 / 0% on reworded pairs for both C and G, including the exact guide. Independent questions C 0 / 0 / 0.31%, G 0 / 0 / 4.69%. Rejected.

- [R3NR](round3/README.md#r3nr--two-cues-that-arrive-at-different-times) • keep one event of pending evidence. Exact drawing on an early gesture C 93.36 / 89.71 / 92.32%, G 89.39 / 94.14 / 94.34% on lower panels. Both cue orders and new wording passed. Twelve meanings still failed.

- [R3QR](round3/README.md#r3qr--keep-the-quiet-links) • compression to 48 KiB kept C names 93.62 / 97.53 / 91.93%, G 100 / 95.83 / 99.61% with other tasks retained. 24 and 30 KiB lost cup tracking on seed 3 in both families.

- [R3N](round3/README.md#r3n--more-names-and-a-gap-between-cues) • frozen six-meaning delayed point, lower panels C 99.22 / 99.48 / 98.50%, G 97.85 / 99.09 / 99.09%. Both passed six, both failed the full twelve-name, reworded and split-gesture tests.

- [R3G](round3/README.md#r3g--learning-what-the-gesture-means) • one-shot name from pixels, fixed 6,144 links. Factored event pointing C and G 100 / 100 / 100% both panels. Exact pen on first panel C 99.46 / 98.49 / 99.02%, G 98.58 / 99.56 / 99.02%. Shuffling broke pointing. Neither architectural gain met ten points.

- [R3HR](round3/README.md#r3hr--release-pressure-during-visual-activity) • pressure decays with retinal activity. All six tasks in the fresh 128 visits C 111 / 121 / 128 and G 0 / 127 / 126. C passed every visit panel with ordinary clicks retained. No seed passed stop.

- [R3Q](round3/README.md#r3q--what-can-share-a-row) • sharing most rows failed. At the original link count C names 35.29 / 15.63 / 38.28%, G 37.24 / 16.54 / 44.14%. At 7,872 links C 74.87 / 91.67 / 82.03%, G 76.95 / 90.10 / 88.15%. Full C 96.88 / 98.31 / 92.97%, G 100 / 96.88 / 99.74%.

- [R3UR](round3/README.md#r3ur--different-answers-compete-for-space) • the one revision adds competition between different requested values in training. C names 94.53 / 97.92 / 91.67% vs A 21.48 / 16.54 / 18.88% and G 100 / 97.66 / 100%. Mixed retention and session separation passed, rephrasing failed.

- [R3H](round3/results/R3H/digest.txt) • suppress weak pressure or let it decay. C post-conversation tracing rose from zero to 98.87 / 98.42 / 99.55% on panel 2, G to 11.60 / 98.18 / 87.36%. Suppression lost all intended continuation clicks. Both rejected.

- [R3U](round3/README.md#r3u--which-word-survived) • removing topic labels gave C 83.85 / 88.93 / 79.56% and G 86.85 / 87.11 / 72.01% on names. The second newline enabled global reset. Zero stale names, mixed retention passed, rewording failed. Neither family cleared all seeds.

- [R3V](round3/README.md#r3v--transfer-and-stale-answers) • R3R transferred poorly. C scored 68.01 / 79.76 / 77.23% mixed known and 23.44 / 0 / 25% on new wordings. Exact stale names after blank were 79 / 79 / 100 out of 128 in C, 108 / 108 / 101 in G, zero in A. Compact parity 3,072/3,072 per seed.

- [R3R](round3/README.md#r3r--learning-where-to-write) • learned context and local reset lifted names from 23.18 / 16.28 / 17.71% to 94.40 / 93.36 / 93.36% on 48-turn stress cases. Matched GRU routing got 100 / 100 / 98.44%. Both passed here, with grouping labels and eightfold link state.

- [R3M](round3/README.md#r3m--privileged-role-control) • perfect role labels plus eight times the native link state changed names from 21.75 / 17.32 / 18.23% to 38.15 / 99.74 / 100%. Circular shifts at constant width got 6.12 / 6.38 / 14.84%. Labels and larger banks alone were unreliable.

- [R3P](round3/README.md#r3p--two-roles) • v1.1 kept one name and followed exchanged links in 128 / 128 / 128 cases out of 128. Add a second name and it gave the first correctly just 54 / 0 / 24 times. Different roles read similar addresses.

- [R3D](round3/README.md#r3d--whose-name) • on 48 turns with five name fields v1.1 scored 21.75 / 17.06 / 18.49% on names, 45.80 / 34.47 / 45.31% on delayed known queries, 60.94 / 65.31 / 76.56% on unknowns and 95.31 / 69.27 / 97.92% on drawings. Correct transcript feedback did not fix the name failures.

- [R3K](round3/results/R3K.json) • time-scaled held writes kept 87.50 / 92.71 / 84.38% of corrected toy facts at 100 Hz against 10.42 / 7.29 / 8.33% per sample. Joint write and reset split error below 8e-16 for all three. Numerical replication only.

# Round two · What the circuit can learn

[Handoff and raw files](README.md) · [Methods and tests](TESTS.md) · [Assumptions and limits](ASSUMPTIONS.md) ·
[Drawing cases](round2/checks/drawings/README.md) ·
[Four leads for Claude with per-seed comparisons](round2/LEADS.md) · [Read the v1 scorecard first](STATUS.md) · [Tests and forecasts](LOG.md)

Updated 16 December 2026 in Sydney. [The final companion](#final-companion-exam)
passed **5 of 9** gates against 2 for the paired GRU. It traced
accurately on its own but failed to start tracing after speech.
[The original drawing lesson](round2/LEADS.md#1-what-960-of-960-actually-tested)
got 960/960 corrected plans and lost earlier skills. Its revision
restored the old visit counts and lost most corrected plans. The
[pulse circuit](round2/CASCADE.md) is a separate experiment.

[One line per experiment](#one-line-per-experiment) ·
[Retention through training](round2/HISTORY.md) ·
[Local companion](round2/README.md#circuit-companion) ·
[Rental costs](COSTS.md) · [Which files are included](round2/RUNS.md#what-the-archive-covers).

<!-- first line of seed index -->
## One line per experiment

193 rows including controls, repeats, engineering checks and both rounds.
The study links to the measured figures. The change links to the
implementation. Each line reports **one stated measure** from the
test, including failures. Consult the linked plan and entire report
for the other criteria, supervision, held cases and prior predictions.
A high count in one column never replaces a missed gate.

**Seeds 1 · 2 · 3**, in order. C is the circuit and G its paired GRU.
F is the fixed circuit and P a GRU with the temporary connection
budget. In SX, D is direct recurrence and S adds a series gate.
**In PW1R and all its probes, P is diagnostic.** P2 failed
[the replay checks](round2/results/PVR/digest.txt). Its results are retained.
In round one, M and H are the earlier circuit and GRU with a notebook.
The three scores can reuse the same test cases. They are separate
fits. Test questions can recur across seeds. Four early window
and chat checks used M alone for a software replay. They provide
no paired evidence of ability. The five early software and
archive rows read their linked JSON directly.

[Run settings and commands](round2/RUNS.md) · [Training receipts](round2/checks/receipts/)
· [Four leads](round2/LEADS.md) · [Skill retention](round2/HISTORY.md)
· [Score locations](round2/seed_rows.csv) · [Check the index](round2/seed_index.py).
Run `python -I -B seed_index.py` from the round2 directory.

### First round with the original speaker

| Study | What changed | Measure | Scores | Finding |
|---|---|---|---|---|
| [CF1 fixed](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_native_facts/digest.txt#L8) · [plan](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_native_facts.txt) | [Retained a fixed list of practice values](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_native_facts.py) | Immediate real recall % | M 8.98 · 9.96 · 4.88<br>H 62.89 · 71.48 · 58.98 | The circuit barely recalled a word. |
| [CF1 fresh](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_native_facts/digest.txt#L9) · [plan](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_native_facts.txt) | [Generated new values during practice](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_native_facts.py) | Immediate real recall % | M 39.84 · 49.02 · 34.18<br>H 91.02 · 91.99 · 85.74 | Both improved. Neither retained them through the longest gaps. |
| [CF1-R1](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_hold_revision/digest.txt#L7) · [plan](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_hold_revision.txt) | [Added labelled writes, reads and eight fields](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_hold_revision.py) | Real words at delay 12 % | M 95.70 · 92.58 · 97.27<br>H 97.46 · 98.05 · 99.22 | Strong recall with explicit help. |
| [CF2](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_native_sleep/digest.txt#L5) · [plan](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_native_sleep.txt) | [Consolidated by supervised practice](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_native_sleep.py) | First morning % | M 50.000 · 62.500 · 45.312<br>H 100.000 · 100.000 · 100.000 | The earlier GRU retained far more. |
| [CF3 base](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_stream_check/digest.txt#L8) · [plan](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_stream_check.txt) | [Checked long visits without labelled fields](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_stream_check.py) | All eight % | M 0.00 · 0.00 · 0.00<br>H 0.00 · 0.00 · 0.00 | Long recall collapsed. |
| [CF3 revised](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_stream_check/digest.txt#L32) · [plan](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_stream_check.txt) | [Checked the same visits with fields](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_stream_check.py) | All eight % | M 32.03 · 40.62 · 35.16<br>H 85.16 · 86.72 · 94.53 | M still missed the half-session target. |
| [CF4](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_route_probe/digest.txt#L6) · [plan](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_route_probe.txt) | [Traced unfamiliar wording in the read path](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_route_probe.py) | Sixth form right field /512 | M 54 · 71 · 68<br>H 54 · 71 · 68 | The stored word was often never selected. |
| [CF5](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_session_probe/digest.txt#L6) · [plan](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_session_probe.txt) | [Followed each available answer through spelling](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_session_probe.py) | Spelled /768 | M 643 · 662 · 657<br>H 749 · 748 · 760 | An intact word could still go unspoken. |
| [Archive](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_archive/summary.json) · [plan](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_archive.txt) | [Checked local training snapshots](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_verify_archive.py) | Files checked | M 7 · 7 · 7<br>H 7 · 7 · 7 | All 42 matched the inventory. |
| [Chat fresh](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_chat/fresh.json) · [plan](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_chat.txt) | [Replayed four replies per model](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_chat.py) | Correction right /1 | M 1 · 1 · 0 | Seed 3 missed the correction. |
| [Chat revised](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_chat/r1.json) · [plan](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_chat.txt) | [Replayed after the revision](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_chat.py) | Correction right /1 | M 1 · 1 · 1 | All three got this one correction. |
| [Window](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_chat/viewer.json) · [plan](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_view.txt) | [Showed short-term word fields](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_view.py) | Dog reads /2 | M 2 · 2 · 2 | The display left replies unchanged. |
| [Signal](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_chat/viewer_signal.json) · [plan](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_view_signal.txt) | [Showed when spelling fired](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_view.py) | Signals shown /2 | M 2 · 2 · 2 | The observer left the state intact. |

### From replies to memory and tracking

| Study | What changed | Measure | Scores | Finding |
|---|---|---|---|---|
| [L1](round2/results/L1/digest.txt#L36) · [plan](round2/pass_marks_L1.txt) | [Learned fact writes from replies](round2/train.py) · [test](round2/assess.py) | All eight in familiar visits /128 | C 3 · 0 · 0<br>G 7 · 10 · 20 | Short recall did not carry into long visits. |
| [L1R](round2/results/L1R/digest.txt#L36) · [plan](round2/pass_marks_L1R.txt) | [Practised 24 messages and up to eight topics](round2/rehearse.py) · [test](round2/rescore.py) | All eight in familiar visits /128 | C 109 · 79 · 107<br>G 118 · 122 · 119 | Longer practice helped. C lost too much prior skill. |
| [LX](round2/results/LX/digest.txt#L21) · [plan](round2/pass_marks_LX.txt) | [Checked which words were available before speech](round2/readback.py) | Blind known correct % with live writes | C 38.9 · 15.8 · 29.6<br>G 43.5 · 46.1 · 71.1 | Interruptions damaged storage as well as answers. |
| [N1](round2/results/N1/digest.txt#L6) · [plan](round2/pass_marks_N1.txt) | [Updated slow weights from daily activity](round2/overnight.py) | First cold correct /64 | C 64 · 62 · 64<br>G 63 · 64 · 64 | Both retained facts after losing the live state. |
| [SX](round2/results/SX/digest.txt#L3) · [plan](round2/pass_marks_SX.txt) | [Taught a feedback circuit the three-cup game](round2/switches.py) | Flawless 2,048-event streams /200 | D 200 · 200 · 200<br>S 200 · 200 · 200<br>G 200 · 200 · 200 | Both circuit designs and the GRU sustained tracking. |
| [P1](round2/results/P1/digest.txt#L3) · [plan](round2/pass_marks_P1.txt) | [Asked about three animals after six moves](round2/places_fit.py) · [test](round2/places_test.py) | Held final /384 | C 116 · 113 · 126<br>G 141 · 137 · 144 | Neither followed the exchanges reliably. |
| [P1R](round2/results/P1R/digest.txt#L20) · [plan](round2/pass_marks_P1R.txt) | [Added learned symmetric connections](round2/links_fit.py) · [test](round2/links_test.py) | Fresh held final /384 | C 120 · 122 · 122<br>G 119 · 146 · 124 | A new matrix alone did not solve tracking. |
| [PX](round2/results/PX/digest.txt#L9) · [plan](round2/pass_marks_PX.txt) | [Asked at each point in P1R](round2/places_probe.py) | After six changes /2,304 | C 759 · 811 · 799<br>G 804 · 846 · 784 | Knowledge broke down as moves accumulated. |

### Pointing and composing drawings

| Study | What changed | Measure | Scores | Finding |
|---|---|---|---|---|
| [J1](round2/results/J1/digest.txt#L17) · [plan](round2/pass_marks_J1.txt) | [Joined commands, pixels and the existing speaker](round2/handpractice.py) · [test](round2/world.py) | New named reaches /384 | C 292 · 371 · 252<br>G 49 · 96 · 82 | New requests and corrections caused errors. |
| [J1R](round2/results/J1R/digest.txt#L17) · [plan](round2/pass_marks_J1R.txt) | [Varied requests and included quiet corrections](round2/steadier.py) · [test](round2/steady_test.py) | New named reaches /384 | C 384 · 384 · 384<br>G 383 · 384 · 384 | Broader lessons rescued the hand. |
| [J1R paired](round2/results/J1R/paired.txt#L4) · [plan](round2/pass_marks_J1R.txt) | [Replayed the six old wordings](round2/steadier.py) · [test](round2/steady_test.py) | Old reaches /384 | C 384 · 384 · 374<br>G 384 · 368 · 384 | Scores held on the original prompts. |
| [JX](round2/results/JX/digest.txt#L5) · [plan](round2/pass_marks_JX.txt) | [Switched memories between histories](round2/handover.py) | Both answers followed donor after 24 /384 | C 370 · 370 · 380<br>G 379 · 360 · 374 | Speech and action shared remembered information. |
| [D1](round2/results/D1/digest.txt#L6) · [plan](round2/pass_marks_D1.txt) | [Made the hand follow a plan from words](round2/pen_practice.py) · [test](round2/pen_test.py) | Reserved angles made /attempts | C 4/103 · 0/100 · 0/108<br>G 0/100 · 2/107 · 6/104 | Poor control on the first drawing test. |
| [D1R](round2/results/D1R/digest.txt#L6) · [plan](round2/pass_marks_D1R.txt) | [Taught the intended aim more directly](round2/sketch_fit.py) · [test](round2/sketch_test.py) | Reserved angles made /attempts | C 0/101 · 0/101 · 280/280<br>G 109/200 · 0/101 · 0/101 | One strong C run masked two collapses. |
| [D1R paired](round2/results/D1R/paired.txt#L3) · [plan](round2/pass_marks_D1R.txt) | [Kept the original geometry and prompts](round2/sketch_fit.py) · [test](round2/sketch_test.py) | Drawings made /attempts | C 0/432 · 0/432 · 1064/1064<br>G 556/824 · 0/432 · 0/432 | The unchanged sample still exposed failures. |
| [DX](round2/results/DX/digest.txt#L3) · [plan](round2/pass_marks_DX.txt) | [Measured command polarity in D1R](round2/polarity.py) | Signed mean on commands | C -0.99973 · -0.99854 · +0.99870<br>G +0.58586 · -0.36490 · -0.99339 | Positive and negative conventions both emerged. |
| [M1](round2/results/M1/digest.txt#L9) · [plan](round2/pass_marks_M1.txt) | [Composed three nouns into twelve strokes](round2/picture_fit.py) · [test](round2/picture_test.py) | New whole pictures /192 | C 0 · 0 · 0<br>G 0 · 0 · 0 | Held triples worked until the wording changed. |
| [M1R](round2/results/M1R/digest.txt#L9) · [plan](round2/pass_marks_M1R.txt) | [Varied grammar independently of objects](round2/captions.py) | New whole pictures /192 | C 192 · 192 · 192<br>G 192 · 192 · 192 | Familiar pieces combined in new phrases. |
| [M1Rf](round2/results/M1Rf/digest.txt#L9) · [plan](round2/pass_marks_M1R.txt) | [Repeated M1R with a fresh sample](round2/captions.py) | New whole pictures /192 | C 192 · 192 · 192<br>G 160 · 160 · 192 | C held up. Two G runs lost 32 pictures. |

### Tracing, correcting and combining skills

| Study | What changed | Measure | Scores | Finding |
|---|---|---|---|---|
| [E1](round2/results/E1/digest.txt#L8) · [plan](round2/pass_marks_E1.txt) | [Traced with a moving image patch](round2/eye_fit.py) · [test](round2/eye_test.py) | Started and finished % | C 89.26 · 90.19 · 87.77<br>G 16.08 · 86.66 · 84.56 | C narrowly missed the trace gate. |
| [E1R](round2/results/E1R/digest.txt#L8) · [plan](round2/pass_marks_E1R.txt) | [Delayed the lift by one motor tick](round2/last_tick.py) | Started and finished % | C 98.08 · 98.36 · 98.35<br>G 16.35 · 97.99 · 80.81 | C passed after a 20 ms design change. |
| [E1Rf](round2/results/E1Rf/digest.txt#L8) · [plan](round2/pass_marks_E1R.txt) | [Repeated tracing on fresh streams](round2/last_tick.py) | Started and finished % | C 98.48 · 98.40 · 98.57<br>G 19.24 · 98.31 · 81.71 | C retained the improvement. |
| [W1](round2/results/W1/digest.txt#L10) · [plan](round2/pass_marks_W1.txt) | [Stored an editable picture description](round2/project_fit.py) · [test](round2/project_test.py) | Both corrected histories exact /192 | C 20 · 21 · 8<br>G 0 · 4 · 0 | Saying the right words did not ensure the strokes. |
| [W1R](round2/results/W1R/digest.txt#L10) · [plan](round2/pass_marks_W1R.txt) | [Sharpened updates and reweighted path errors](round2/polish_fit.py) · [test](round2/polish_test.py) | Both corrected histories exact /192 | C 192 · 192 · 192<br>G 188 · 192 · 184 | Restored precision in familiar language. |
| [W1Rf](round2/results/W1Rf/digest.txt#L12) · [plan](round2/pass_marks_W1R.txt) | [Rechecked W1R with different wording](round2/polish_test.py) | New-wording pairs exact /192 | C 71 · 90 · 112<br>G 117 · 145 · 123 | New wording still broke entire visits. |
| [F1](round2/results/F1/dialogue.txt#L9) · [plan](round2/pass_marks_F1.txt) | [Learned which unlabelled correction to apply](round2/refer_fit.py) · [test](round2/refer_test.py) | Familiar whole pairs /224 | C 118 · 165 · 130<br>G 142 · 212 · 198 | Correcting by context alone remained unreliable. |
| [F1R](round2/results/F1R/dialogue.txt#L9) · [plan](round2/pass_marks_F1R.txt) | [Practised contrasting correction targets](round2/contrast_fit.py) · [test](round2/revision_test.py) | Familiar whole pairs /224 | C 176 · 220 · 194<br>G 174 · 217 · 194 | The contrast improved follow-up behaviour. |
| [F1R fresh](round2/results/F1R/additional.txt#L7) · [plan](round2/pass_marks_F1R.txt) | [Changed values, hints and follow-ups together](round2/contrast_fit.py) · [test](round2/revision_test.py) | B whole pairs /224 | C 117 · 163 · 134<br>G 75 · 102 · 164 | A fresh vocabulary still broke conversations. |
| [I1](round2/results/I1R/continuous.txt#L4) · [plan](round2/pass_marks_I1.txt) | [Examined all skills on one model](round2/assemble.py) · [test](round2/integrated_test.py) | All six outcomes /128 | C 1 · 0 · 0<br>G 0 · 0 · 1 | Acting interfered with subsequent recall. |
| [K1](round2/results/K1/digest.txt#L6) · [plan](round2/pass_marks_K1.txt) | [Reopened portable I1R on CPU](round2/deliver.py) | Ticks in exact replay | C 1424 · 1424 · 1424<br>G 1424 · 1424 · 1424 | All packages and restores matched. |
| [IX](round2/results/IX/digest.txt#L6) · [plan](round2/pass_marks_IX.txt) | [Restored old word matrices after acting](round2/interference.py) | Restored colour /128 | C 128 · 128 · 128<br>G 128 · 128 · 128 | The interference involved word memory. |
| [I1R](round2/results/I1R/continuous.txt#L5) · [plan](round2/pass_marks_I1R.txt) | [Mixed the activities during practice](round2/mix_fit.py) · [test](round2/mix_test.py) | All six outcomes /128 on original | C 113 · 128 · 128<br>G 0 · 128 · 123 | Improved visits. The harder repeat failed. |
| [I1R fresh](round2/results/I1R/continuous.txt#L6) · [plan](round2/pass_marks_I1R.txt) | [Changed the uninterrupted history sample](round2/mix_fit.py) · [test](round2/mix_test.py) | Six outcomes /128 | C 104 · 128 · 128<br>G 0 · 128 · 119 | Whole visits were less reliable than single skills. |

### Chaining clues and following a route

| Study | What changed | Measure | Scores | Finding |
|---|---|---|---|---|
| [H1](round2/results/H1/digest.txt#L13) · [plan](round2/pass_marks_H1.txt) | [Linked invented words to targets](round2/alias_fit.py) · [test](round2/alias_test.py) | Both histories and outputs at six links /192 | C 0 · 0 · 0<br>G 0 · 0 · 62 | Speech could succeed while movement failed. |
| [H1R](round2/results/H1R/digest.txt#L11) · [plan](round2/pass_marks_H1R.txt) | [Restarted movement output and rehearsed prior tasks](round2/direct_fit.py) · [test](round2/direct_test.py) | Both right at three links /384 | C 384 · 384 · 379<br>G 3 · 372 · 384 | Direct links recovered. Longer chains remained weak. |
| [H1R fresh](round2/results/H1R/comparison.txt#L6) · [plan](round2/pass_marks_H1R.txt) | [Repeated three-link histories on new requests](round2/direct_fit.py) · [test](round2/direct_test.py) | D joint answers /384 | C 384 · 384 · 376<br>G 0 · 370 · 384 | The combined three-link test repeated. |
| [HX](round2/results/HX/digest.txt#L7) · [plan](round2/pass_marks_HX.txt) | [Decoded intermediate alias choices](round2/chain_probe.py) | Complete six-link question paths /384 | C 272 · 384 · 384<br>G 384 · 384 · 384 | A readable internal chain did not guarantee a reach. |
| [HC](round2/results/HC/digest.txt#L8) · [plan](round2/pass_marks_HC.txt) | [Reversed two definitions of one word](round2/meaning_test.py) | Ordinary joint pairs on T /192 | C 0 · 0 · 0<br>G 0 · 0 · 0 | The latest definition was unreliable. |
| [HCR](round2/results/HCR/digest.txt#L6) · [plan](round2/pass_marks_HCR.txt) | [Changed gain and projected keys away from their values](round2/separate_test.py) | Both interventions on T, joint pairs /192 | C 9 · 168 · 145<br>G 1 · 162 · 186 | The mechanisms did not generalize consistently. |
| [HV](round2/results/HV/digest.txt#L5) · [plan](round2/pass_marks_HV.txt) | [Checked whether low address similarity reflected length](round2/length_test.py) | First median address cosine | C 0.4922243 · 0.9999984 · 0.5424908<br>G 0.9997335 · 0.9997643 · 0.9999904 | Normalizing addresses did not eliminate the issue. |
| [HZ](round2/results/HZ/digest.txt#L5) · [plan](round2/pass_marks_HZ.txt) | [Blanked intermediate values for one read](round2/constraint_test.py) | Three-link joint with blanks /384 | C 382 · 1 · 278<br>G 0 · 0 · 17 | Storage could carry information beyond individual values. |
| [HD](round2/results/HD/digest.txt#L5) · [plan](round2/pass_marks_HD.txt) | [Separated selecting a spot from moving there](round2/reach_detail.py) | Right nearest among three /384 | C 306 · 384 · 288<br>G 384 · 384 · 384 | Choosing a target and reaching it precisely differ. |
| [HP](round2/results/HP/digest.txt#L8) · [plan](round2/pass_marks_HP.txt) | [Kept full writing time but gave one read step](round2/write_probe.py) | Six-link joint /384 | C 298 · 0 · 28<br>G 0 · 0 · 6 | Some work occurred during storage. Results varied. |
| [Y1](round2/results/Y1/digest.txt#L6) · [plan](round2/pass_marks_Y1.txt) | [Updated a position from spoken moves](round2/route_fit.py) · [test](round2/route_test.py) | After eight, said and reached /384 | C 0 · 2 · 0<br>G 15 · 307 · 384 | Acknowledging moves gave little evidence of tracking. |
| [Y1R](round2/results/Y1R/digest.txt#L7) · [plan](round2/pass_marks_Y1R.txt) | [Modulated feedback and practised routes](round2/modulate_fit.py) · [test](round2/modulate_test.py) | After eight, said and reached /384 | C 366 · 371 · 384<br>G 7 · 377 · 384 | Recovered short routes but not sustained tracking. |
| [YX](round2/results/YX/digest.txt#L10) · [plan](round2/pass_marks_YX.txt) | [Asked five continuations from the same position](round2/orientation.py) | All five correct /384 | C 0 · 0 · 0<br>G 296 · 42 · 364 | Facing and location were not reliably preserved. |
| [YX revised](round2/results/YX/second.txt#L10) · [plan](round2/pass_marks_YX.txt) | [Repeated the five probes after Y1R](round2/orientation.py) | All five correct /384 | C 9 · 20 · 384<br>G 384 · 203 · 383 | All five answers still varied between seeds. |
| [YC](round2/results/YC/second.txt#L4) · [plan](round2/pass_marks_YC.txt) | [Exhausted short continuations from Y1R states](round2/transition_play.py) | All sixteen familiar answers /384 | C 384 · 384 · 384<br>G 384 · 384 · 384 | Short transitions were learnable. |
| [YC base](round2/results/YC/digest.txt#L4) · [plan](round2/pass_marks_YC.txt) | [Exhausted the same short continuations on Y1](round2/transition_play.py) | All sixteen familiar answers /384 | C 86 · 245 · 4<br>G 384 · 384 · 384 | The original direction rule lost whole groups. |
| [THb](round2/checks/THb/digest.txt#L42) · [plan](round2/pass_marks_TH.txt) | [Measured subject transfer on H1R](round2/topic_test.py) | Correct and exclusive /654 | C 61 · 106 · 69<br>G 24 · 65 · 71 | The spelling task altered topic use. |

### Conversation and binding several facts

| Study | What changed | Measure | Scores | Finding |
|---|---|---|---|---|
| [Q1](round2/results/Q1/digest.txt#L6) · [plan](round2/pass_marks_Q1.txt) | [Taught twelve-turn visits](round2/social_fit.py) · [test](round2/social_test.py) | Whole familiar visits /512 | C 407 · 360 · 49<br>G 330 · 476 · 452 | Individual turns hid frequent broken visits. |
| [Q1R](round2/results/Q1R/digest.txt#L6) · [plan](round2/pass_marks_Q1R.txt) | [Used a smooth mixture and broader lessons](round2/varied_fit.py) · [test](round2/varied_test.py) | Whole familiar visits /512 | C 512 · 512 · 512<br>G 512 · 512 · 512 | Familiar visits recovered. New wording stayed hard. |
| [Q1R fresh](round2/results/Q1R/fresh.txt#L7) · [plan](round2/pass_marks_Q1R.txt) | [Changed names, histories and B replies](round2/varied_fit.py) · [test](round2/varied_test.py) | B full visits /512 | C 97 · 88 · 65<br>G 76 · 114 · 86 | New wording still caused losses. |
| [QX](round2/results/QX/digest.txt#L10) · [plan](round2/pass_marks_QX.txt) | [Reworded past versus present independently](round2/wording_trial.py) | Whole fresh HH visits /512 | C 102 · 108 · 99<br>G 61 · 116 · 110 | Both earlier and current wording mattered. |
| [QA](round2/results/QA/digest.txt#L6) · [plan](round2/pass_marks_QA.txt) | [Removed rounding from the picture mixture](round2/blend_check.py) | Familiar whole visits /512 | C 512 · 512 · 512<br>G 512 · 512 · 512 | Rounding impaired ordinary speech. |
| [TH](round2/results/TH/digest.txt#L9) · [plan](round2/pass_marks_TH.txt) | [Changed the subject on a matched question](round2/topic_test.py) | I1R correct and exclusive /654 | C 398 · 439 · 326<br>G 270 · 363 · 342 | Topic mention overstated transfer. |
| [TA](round2/results/TA/digest.txt#L8) · [plan](round2/pass_marks_TA.txt) | [Exchanged letter columns of the topic state](round2/anonymous_test.py) | First intro follows donor /218 | C 116 · 151 · 165<br>G 1 · 87 · 160 | Subject moved. Too few cases to grade content. |
| [A1b](round2/results/A1b/digest.txt#L5) · [plan](round2/pass_marks_A1b.txt) | [Asked for pets of four new people before practice](round2/guest_bound.py) | Groups correct /192 | C 0 · 0 · 0<br>G 0 · 0 · 0 | Existing addresses collapsed unknown names. |
| [A1](round2/results/A1/digest.txt#L67) · [plan](round2/pass_marks_A1.txt) | [Let the name letters affect the address](round2/guest_fit.py) · [test](round2/guest_test.py) | All four correct /192 | C 191 · 190 · 189<br>G 182 · 190 · 185 | Disjoint names worked. Wording transfer fell. |
| [AX](round2/results/AX/digest.txt#L8) · [plan](round2/pass_marks_AX.txt) | [Changed just introductions, corrections or queries](round2/guest_cross.py) | Reworded introductions /192 groups | C 99 · 62 · 16<br>G 153 · 81 · 167 | How people were introduced mattered. |
| [R1](round2/results/R1/digest.txt#L50) · [plan](round2/pass_marks_R1.txt) | [Fed back the model’s own answer](round2/reply_fit.py) · [test](round2/reply_test.py) | Own colour after 24 interruptions /768 | C 439 · 253 · 426<br>G 768 · 768 · 768 | G retained it more consistently. |
| [R1R](round2/results/R1R/digest.txt#L128) · [plan](round2/pass_marks_R1R.txt) | [Let replies change the word memory](round2/echo_fit.py) · [test](round2/echo_test.py) | Fresh own colour after 24 /768 | C 764 · 766 · 768<br>G 768 · 768 · 768 | Long retention nearly recovered. |
| [V2b](round2/results/V2b/digest.txt#L5) · [plan](round2/pass_marks_V2b.txt) | [Put three declarations into one message](round2/several_limit.py) | Whole triples /192 | C 0 · 0 · 0<br>G 0 · 0 · 0 | The pooled update could not preserve all three. |
| [V2](round2/results/V2/digest.txt#L66) · [plan](round2/pass_marks_V2.txt) | [Updated word memory during the message](round2/several_fit.py) · [test](round2/several_test.py) | Whole triples /192 | C 192 · 192 · 192<br>G 192 · 192 · 192 | Both learned to keep the three names. |
| [VX](round2/results/VX/digest.txt#L7) · [plan](round2/pass_marks_VX.txt) | [Changed statement or question separately](round2/several_cross.py) | Only statement changed /192 | C 169 · 65 · 34<br>G 81 · 54 · 85 | Rewording the statement broke binding. |
| [Q1b](round2/checks/Q1b/digest.txt#L6) · [plan](round2/pass_marks_Q1.txt) | [Measured before social practice](round2/social_test.py) | Whole familiar visits /512 | C 0 · 0 · 0<br>G 0 · 0 · 0 | The untrained parent lacked dialogue coverage. |
| [Q1Rb](round2/checks/Q1Rb/digest.txt#L7) · [plan](round2/pass_marks_Q1R.txt) | [Measured before the new Q1R lesson](round2/varied_test.py) | New wording whole /512 | C 0 · 0 · 0<br>G 0 · 0 · 4 | Fresh grammar remained difficult. |
| [A1u](round2/results/A1/digest.txt#L7) · [plan](round2/pass_marks_A1.txt) | [Kept ordinary name addresses](round2/guest_fit.py) · [test](round2/guest_test.py) | All four groups correct /192 | C 0 · 0 · 0<br>G 0 · 0 · 0 | Without letter addresses the problem persisted. |
| [R1u](round2/results/R1/digest.txt#L14) · [plan](round2/pass_marks_R1.txt) | [Provided user input at the reply connection](round2/reply_fit.py) · [test](round2/reply_test.py) | Own colour after 24 interruptions /768 | C 235 · 235 · 263<br>G 230 · 265 · 274 | It could not reliably know its own choice. |
| [R1Ru](round2/results/R1R/digest.txt#L20) · [plan](round2/pass_marks_R1R.txt) | [Kept the user-input control during revision](round2/echo_fit.py) · [test](round2/echo_test.py) | Fresh own colour after 24 /768 | C 260 · 248 · 253<br>G 266 · 251 · 251 | No dependable self-recall without reply input. |
| [V2u](round2/results/V2/digest.txt#L6) · [plan](round2/pass_marks_V2.txt) | [Pooled the three declarations before writing](round2/several_fit.py) · [test](round2/several_test.py) | Whole triples /192 | C 0 · 0 · 0<br>G 0 · 0 · 0 | Extra practice with pooling did not solve the bound. |

### Drawing plans, cold restarts and clicks

| Study | What changed | Measure | Scores | Finding |
|---|---|---|---|---|
| [O1](round2/results/O1/digest.txt#L8) · [plan](round2/pass_marks_O1.txt) | [Separated a shared curve from its displacement](round2/spatial_fit.py) · [test](round2/spatial_test.py) | Corrected whole plan /320 | C 320 · 320 · 320<br>G 122 · 320 · 320 | C got every pair while losing earlier visits. |
| [O1R](round2/results/O1R/digest.txt#L8) · [plan](round2/pass_marks_O1R.txt) | [Penalized interference and rehearsed old messages](round2/position_fit.py) · [test](round2/position_test.py) | Corrected whole plan /320 | C 320 · 32 · 6<br>G 0 · 56 · 104 | Earlier visits recovered. Edited plans suffered. |
| [OX](round2/results/OX/digest.txt#L10) · [plan](round2/pass_marks_OX.txt) | [Isolated the picture update on new histories](round2/page_test.py) | Unassisted revised pair drawn /320 | C 320 · 32 · 4<br>G 0 · 52 · 121 | The untouched shape accounted for the C losses. |
| [OY](round2/results/OY/digest.txt#L16) · [plan](round2/pass_marks_OY.txt) | [Softened only opening write strength](round2/strength_test.py) | Rescued condition H whole /320 | C 320 · 320 · 320<br>G 105 · 320 · 320 | Recovered C in a timed intervention only. |
| [N2](round2/results/N2/digest.txt#L9) · [plan](round2/pass_marks_N2.txt) | [Compressed the update without prompts](round2/silent_night.py) | New owners first morning /64 | C 39 · 41 · 50<br>G 50 · 53 · 55 | The compact update lost too much. |
| [N2R](round2/results/N2R/digest.txt#L11) · [plan](round2/pass_marks_N2R.txt) | [Used simultaneous activity limited to rank six](round2/activity_test.py) | Primary direct on new N /64 | C 44 · 37 · 28<br>G 37 · 35 · 46 | A smaller weight update lost old answers. |
| [N2R full](round2/results/N2R/digest.txt#L12) · [plan](round2/pass_marks_N2R.txt) | [Allowed full rank on the same night](round2/activity_test.py) | Full control on new N /64 | C 64 · 64 · 64<br>G 64 · 64 · 64 | The full control worked better than rank six. |
| [Z1](round2/results/Z1/digest.txt#L118) · [plan](round2/pass_marks_Z1.txt) | [Connected spelling to a second association](round2/compose_fit.py) · [test](round2/compose_test.py) | Say and reach after correction /384 | C 0 · 0 · 384<br>G 4 · 318 · 332 | Only one circuit succeeded reliably. |
| [Z1R](round2/results/Z1R/digest.txt#L118) · [plan](round2/pass_marks_Z1R.txt) | [Favoured spelling from the start and changed practice](round2/compose_revision.py) · [test](round2/compose_retest.py) | Say and reach after correction /384 | C 362 · 342 · 337<br>G 3 · 360 · 384 | Words recovered before reliable reaches. |
| [Z1R fresh](round2/results/Z1R/fresh.txt#L103) · [plan](round2/pass_marks_Z1R.txt) | [Repeated the two-clue correction on new names](round2/compose_revision.py) · [test](round2/compose_retest.py) | C joint outcomes /384 | C 355 · 335 · 346<br>G 4 · 368 · 382 | Reaching still varied by seed. |
| [ZX](round2/results/ZX/digest.txt#L7) · [plan](round2/pass_marks_ZX.txt) | [Read the intermediate spelling route in Z1](round2/compose_trace.py) | Spelling weight at least half on C ask /384 | C 0 · 0 · 384<br>G 384 · 384 · 384 | Access to the spelling varied by training run. |
| [ZX revised](round2/results/ZX/second.txt#L7) · [plan](round2/pass_marks_ZX.txt) | [Checked the spelling path after Z1R](round2/compose_trace.py) | Spelling weight at least half on C ask /384 | C 384 · 384 · 384<br>G 384 · 384 · 384 | High access alone does not prove correct routing. |
| [J2](round2/results/J2/digest.txt#L8) · [plan](round2/pass_marks_J2.txt) | [Learned pressure alongside movement](round2/contact_fit.py) · [test](round2/contact_test.py) | Both click and point correct on F | C 179/192 · 180/192 · 191/192<br>G 191/192 · 192/192 · 192/192 | Familiar clicks did not ensure safe behaviour. |
| [J2R](round2/results/J2R/digest.txt#L8) · [plan](round2/pass_marks_J2R.txt) | [Rehearsed old hand drive and negative instructions](round2/pressure_fit.py) · [test](round2/pressure_second.py) | Both click and point correct on F | C 175/192 · 180/192 · 191/192<br>G 190/192 · 189/192 · 164/192 | Recovered old visits. Some wrong presses remained. |
| [J2R fresh](round2/results/J2R/fresh.txt#L5) · [plan](round2/pass_marks_J2R.txt) | [Replayed the click and point request on new targets](round2/pressure_fit.py) · [test](round2/pressure_second.py) | F pairs | C 171/192 · 180/192 · 192/192<br>G 191/192 · 185/192 · 164/192 | The click test still lost complete pairs. |
| [Z1E](round2/results/Z1/digest.txt#L129) · [plan](round2/pass_marks_Z1E.txt) | [Changed which of two pets was requested](round2/compose_panels.py) · [test](round2/compose_test.py) | Both actions on E /384 | C 0 · 0 · 384<br>G 1 · 314 · 349 | The original composition did not transfer reliably. |
| [Z1b](round2/checks/Z1b/digest.txt#L10) · [plan](round2/pass_marks_Z1.txt) | [Measured two-link use before the new lesson](round2/compose_test.py) | Say and reach /384 | C 0 · 0 · 0<br>G 0 · 0 · 0 | The parent did not already solve it. |
| [Z1u](round2/results/Z1/digest.txt#L10) · [plan](round2/pass_marks_Z1.txt) | [Disconnected the spelling route](round2/compose_fit.py) · [test](round2/compose_test.py) | Say and reach after correction /384 | C 0 · 0 · 0<br>G 0 · 0 · 0 | Control failed the two-link task. |
| [Z1Ru](round2/results/Z1R/digest.txt#L10) · [plan](round2/pass_marks_Z1R.txt) | [Repeated the disconnected control](round2/compose_revision.py) · [test](round2/compose_retest.py) | Say and reach after correction /384 | C 0 · 0 · 0<br>G 0 · 0 · 0 | The revision still needed that connection. |
| [J2b](round2/checks/J2b/digest.txt#L8) · [plan](round2/pass_marks_J2.txt) | [Tested clicks on Z1R before pressure training](round2/contact_test.py) | F click and point pairs | C 0/192 · 0/192 · 0/192<br>G 0/192 · 0/192 · 0/192 | The old hand did not deliver the click. |
| [JN](round2/checks/JN/digest.txt#L4) · [plan](round2/pass_marks_J2R.txt) | [Checked fresh clicks before learning pressure](round2/pressure_second.py) | Z1R F both /192 | C 0/192 · 0/192 · 0/192<br>G 0/192 · 0/192 · 0/192 | Earlier pointing did not establish clicks. |

### Final companion tests

| Study | What changed | Measure | Scores | Finding |
|---|---|---|---|---|
| [B1p](round2/results/B1p/digest.txt#L5) · [plan](round2/pass_marks_B1p.txt) | [Packaged final learners with overnight state](round2/candidate_package.py) | Buttons p95 CPU ms | C 5.048 · 10.842 · 7.613<br>G 5.582 · 5.853 · 5.343 | Timed movements met the 20 ms target here. |
| [B1n](round2/results/B1n/digest.txt#L10) · [plan](round2/pass_marks_B1n.txt) | [Restarted from changed weights twice](round2/candidate_night.py) | New owners, first held /128 | C 76 · 124 · 116<br>G 104 · 122 · 116 | Full cold-start criteria failed. |
| [B1s](round2/results/B1s/digest.txt#L11) · [plan](round2/pass_marks_B1s.txt) | [Restored the whole state mid-action](round2/resume_run.py) | Identical resumes | C 48/48 · 48/48 · 48/48<br>G 48/48 · 48/48 · 48/48 | Exact replay included the errors. |
| [B1c](round2/results/B1c/digest.txt#L8) · [plan](round2/pass_marks_B1c.txt) | [Combined corrections, clicks, drawing and a night](round2/visit_run.py) | Strict visits /120 | C 120 · 120 · 113<br>G 0 · 2 · 2 | C often finished this scripted scenario. |
| [B1i](round2/results/B1i/digest.txt#L16) · [plan](round2/pass_marks_B1i.txt) | [Interrupted a successful moving pair](round2/interrupt_test.py) | Later presses after stop /eligible | C 10/192 · 39/163 · 16/192<br>G 0/188 · 0/192 · 0/163 | Unsafe presses remained. |
| [B1t](round2/results/B1t/digest.txt#L9) · [plan](round2/pass_marks_B1t.txt) | [Misspelled the role in the question](round2/typing_test.py) | Exact replies /768 | C 75 · 89 · 106<br>G 105 · 162 · 56 | The mapping of misspelled roles collapsed. |
| [B1x](round2/results/B1x/digest.txt#L65) · [plan](round2/pass_marks_B1x.txt) | [Repeated supplementary tests on final weights](round2/candidate_second.py) | Second corrected plan /320 | C 320 · 32 · 4<br>G 0 · 54 · 112 | Recalling the unedited shape remained brittle. |
| [B1f](round2/results/B1f/digest.txt#L15) · [plan](round2/pass_marks_B1f.txt) | [Changed telling, correcting and asking together](round2/candidate_read.py) | All eight right /128 | C 19 · 32 · 16<br>G 16 · 30 · 41 | No seed met 64 on the new phrasing. |
| [B1](round2/results/B1/observations.txt#L58) · [plan](round2/pass_marks_B1.txt) | [Combined nine frozen gates](round2/candidate_extra.py) · [test](round2/candidate_report.py) | Six later outcomes, fresh /128 | C 110 · 121 · 128<br>G 0 · 128 · 118 | C passed 5/9 and G 2/9. Both failed the preceding trace. |
| [B1v](round2/results/B1v/digest.txt#L13) · [plan](round2/pass_marks_B1v.txt) | [Cleared one pressure value after three messages](round2/after_speech.py) · [test](round2/after_report.py) | Fresh starts and finishes with intervention % | C 99.31 · 99.08 · 99.08<br>G 14.95 · 99.08 · 85.47 | One residual setting could hide and restore C tracing. |
| [K2](round2/results/K2/digest.txt#L64) · [plan](round2/pass_marks_K2.txt) | [Learnt to type remembered names after clicking](round2/tap_fit.py) · [test](round2/tap_test.py) | Strict click and type /384 | C 382 · 364 · 380<br>G 4 · 92 · 116 | Click and typing worked together in C. Fresh wording failed. |
| [K2 wording](round2/results/K2/digest.txt#L8) · [plan](round2/pass_marks_K2.txt) | [Changed the wording of all three kinds of message](round2/tap_fit.py) · [test](round2/tap_test.py) | New wording, both names /192 | C 87 · 100 · 127<br>G 153 · 90 · 100 | No seed of either family cleared the gate. |

### A pulse and the signals it leaves behind

| Study | What changed | Measure | Scores | Finding |
|---|---|---|---|---|
| [CA1](round2/results/CA1/digest.txt#L4) · [plan](round2/pass_marks_CA1.txt) | [Added a local trace on each connection](round2/cascade_fit.py) · [test](round2/cascade_test.py) | Both versions right /768 | C 768 · 767 · 768<br>F 448 · 536 · 492<br>G 491 · 663 · 631 | Wire history helped paired recall. |
| [CA1R](round2/results/CA1R/digest.txt#L4) · [plan](round2/pass_marks_CA1R.txt) | [Rechecked simple recall after the delayed lessons](round2/linger_fit.py) · [test](round2/linger_test.py) | Simple paired recall /768 | C 767 · 768 · 768<br>F 279 · 412 · 289<br>G 508 · 593 · 22 | Retained recall while learning delays. |
| [CAB](round2/results/CAB/digest.txt#L4) · [plan](round2/pass_marks_CAB.txt) | [Separated the question into two pulses](round2/pulse_pair.py) | All three after 12 quiet ticks /768 | C 153 · 203 · 156<br>F 14 · 51 · 8<br>G 1 · 9 · 3 | The first lesson failed to protect the first half. |
| [CAB revised](round2/results/CAB/second.txt#L4) · [plan](round2/pass_marks_CAB.txt) | [Split the question again on CA1R](round2/pulse_pair.py) | All three after 12 quiet ticks /768 | C 753 · 749 · 753<br>F 48 · 54 · 38<br>G 95 · 224 · 0 | The new lesson protected both halves. |
| [CAD](round2/results/CAD/digest.txt#L32) · [plan](round2/pass_marks_CAD.txt) | [Combined varying the gap with shared address halves](round2/linger_fit.py) · [test](round2/linger_test.py) | Both changes, gap 12 triples /768 | C 756 · 753 · 757<br>F 46 · 68 · 36<br>G 102 · 229 · 0 | The combined lesson held incomplete questions. |
| [CADx](round2/results/CADx/digest.txt#L33) · [plan](round2/pass_marks_CADx.txt) | [CA1R from starts drawn during fitting](round2/linger_again.py) | Initial rerun gap 12 triples /768 | C 756 · 753 · 756<br>F 46 · 68 · 36<br>G 27 · 192 · 0 | Starting tensors mattered. Kept both records. |
| [CADx O](round2/results/CADx/digest.txt#L6) · [plan](round2/pass_marks_CADx.txt) | [CA1O from starts drawn during fitting](round2/linger_again.py) | First attempt, gap 12 triples /768 | C 189 · 173 · 177<br>F 9 · 38 · 15<br>G 5 · 10 · 4 | Long gaps still cost answers. |
| [CADx D](round2/results/CADx/digest.txt#L15) · [plan](round2/pass_marks_CADx.txt) | [CA1D from starts drawn during fitting](round2/linger_again.py) | First attempt, gap 12 triples /768 | C 310 · 308 · 295<br>F 38 · 73 · 38<br>G 10 · 13 · 6 | A single change still left a large gap. |
| [CADx Q](round2/results/CADx/digest.txt#L24) · [plan](round2/pass_marks_CADx.txt) | [CA1Q from starts drawn during fitting](round2/linger_again.py) | First attempt, gap 12 triples /768 | C 526 · 434 · 423<br>F 22 · 30 · 12<br>G 18 · 50 · 6 | Most extended groups worked. |
| [CAH](round2/results/CAH/digest.txt#L4) · [plan](round2/pass_marks_CAH.txt) | [Removed self contributions](round2/cascade_paths.py) | Simple pairs, no self /768 | C 765 · 765 · 768<br>F 367 · 447 · 433<br>G 429 · 546 · 537 | Signals between different nodes still carried information. |
| [CAH revised](round2/results/CAH/second.txt#L4) · [plan](round2/pass_marks_CAH.txt) | [Cut self currents after delay practice](round2/cascade_paths.py) | Simple pairs, no self /768 | C 763 · 766 · 767<br>F 146 · 347 · 161<br>G 509 · 554 · 17 | The revised circuit largely kept its answers. |
| [CAJ](round2/results/CAJ/digest.txt#L6) · [plan](round2/pass_marks_CAJ.txt) | [Limited propagation to two crossings](round2/pulse_depth.py) | S blank comparison /768 | C 763 · 764 · 762<br>F 450 · 536 · 495<br>G 396 · 363 · 473 | Two crossings recovered most circuit answers. |
| [CAJ revised](round2/results/CAJ/second.txt#L6) · [plan](round2/pass_marks_CAJ.txt) | [Repeated the two-crossing limit on CA1R](round2/pulse_depth.py) | S blank comparison /768 | C 765 · 768 · 768<br>F 284 · 415 · 301<br>G 432 · 408 · 21 | Most answers arrived within two crossings. |
| [CAM](round2/results/CAM/digest.txt#L6) · [plan](round2/pass_marks_CAM.txt) | [Fixed the incoming choice across stories](round2/pulse_routes.py) | Simple pairs with frequent links /768 | C 500 · 620 · 491<br>F 286 · 404 · 308<br>G 291 · 330 · 267 | One fixed list lost useful signals. |
| [CAM revised](round2/results/CAM/second.txt#L6) · [plan](round2/pass_marks_CAM.txt) | [Used a frequent list of inputs in CA1R](round2/pulse_routes.py) | Simple pairs with frequent links /768 | C 575 · 624 · 416<br>F 214 · 254 · 203<br>G 330 · 361 · 13 | One fixed set still missed many pairs. |
| [CAQ](round2/results/CAQ/digest.txt#L30) · [plan](round2/pass_marks_CAQ.txt) | [Added a 1% disturbance while waiting](round2/pulse_noise.py) | Changed replies at step 15 /2,304 | C 0 · 0 · 0<br>F 45 · 11 · 41<br>G 10 · 15 · 5 | Small perturbations need not grow. |
| [CAR](round2/results/CAR/digest.txt#L5) · [plan](round2/pass_marks_CAR.txt) | [Kept only the largest incoming contribution](round2/rejoin.py) | Simple pairs /768 | C 334 · 407 · 327<br>F 103 · 195 · 136<br>G 202 · 281 · 172 | A single sender was insufficient. |
| [CAR revised](round2/results/CAR/second.txt#L5) · [plan](round2/pass_marks_CAR.txt) | [Kept one strongest sender in CA1R](round2/rejoin.py) | Simple pairs /768 | C 370 · 503 · 379<br>F 103 · 129 · 75<br>G 252 · 237 · 14 | One sender per cell still lost many pairs. |
| [CAS](round2/results/CAS/digest.txt#L8) · [plan](round2/pass_marks_CAS.txt) | [Removed the strongest incoming contribution](round2/pulse_sign.py) | Remaining paths, S pairs /768 | C 763 · 766 · 764<br>F 253 · 324 · 126<br>G 290 · 427 · 324 | The smaller inputs together carried answers. |
| [CAS revised](round2/results/CAS/second.txt#L8) · [plan](round2/pass_marks_CAS.txt) | [Muted the top input in CA1R](round2/pulse_sign.py) | Remaining paths, S pairs /768 | C 766 · 767 · 767<br>F 147 · 234 · 128<br>G 328 · 385 · 16 | Remaining signals sufficed on nearly every pair. |
| [CAT](round2/results/CAT/digest.txt#L5) · [plan](round2/pass_marks_CAT.txt) | [Read at different times after the last pulse](round2/pulse_time.py) | Simple pairs at tick 96 /768 | C 22 · 170 · 102<br>F 48 · 77 · 41<br>G 121 · 73 · 27 | More waiting can destroy an answer. |
| [CAT revised](round2/results/CAT/second.txt#L5) · [plan](round2/pass_marks_CAT.txt) | [Let CA1R continue for 96 steps](round2/pulse_time.py) | Simple pairs at tick 96 /768 | C 163 · 186 · 140<br>F 89 · 44 · 81<br>G 178 · 106 · 3 | Many correct answers disappeared with time. |
| [CAV](round2/results/CAV/digest.txt#L6) · [plan](round2/pass_marks_CAV.txt) | [Held the full pulse for four steps](round2/pulse_exit.py) | S pairs after held input /768 | C 740 · 738 · 728<br>F 45 · 91 · 66<br>G 335 · 337 · 268 | Holding input changed performance. |
| [CAV revised](round2/results/CAV/second.txt#L6) · [plan](round2/pass_marks_CAV.txt) | [Held the same pulse in CA1R](round2/pulse_exit.py) | S pairs after held input /768 | C 687 · 686 · 703<br>F 50 · 62 · 45<br>G 338 · 243 · 34 | Sustained input lost some correct pairs. |
| [CA1O](round2/results/CAD/digest.txt#L5) · [plan](round2/pass_marks_CAD.txt) | [Replayed original lessons](round2/linger_fit.py) · [test](round2/linger_test.py) | Twelve quiet ticks, triples /768 | C 187 · 172 · 178<br>F 9 · 38 · 15<br>G 4 · 9 · 2 | A late clue exposed the loss. |
| [CA1D](round2/results/CAD/digest.txt#L14) · [plan](round2/pass_marks_CAD.txt) | [Varied delay only](round2/linger_fit.py) · [test](round2/linger_test.py) | Twelve quiet ticks, triples /768 | C 312 · 307 · 291<br>F 38 · 73 · 38<br>G 10 · 13 · 6 | Delay alone was insufficient. |
| [CA1Q](round2/results/CAD/digest.txt#L23) · [plan](round2/pass_marks_CAD.txt) | [Made distractors share half of each address](round2/linger_fit.py) · [test](round2/linger_test.py) | Twelve quiet ticks, triples /768 | C 526 · 433 · 424<br>F 22 · 30 · 12<br>G 18 · 49 · 4 | Harder distractors helped some runs. |

### Following a chain and recalling words

| Study | What changed | Measure | Scores | Finding |
|---|---|---|---|---|
| [CP1](round2/results/CP1/digest.txt#L36) · [plan](round2/pass_marks_CP1.txt) | [Asked a pulse to follow two associations](round2/chain_pulse_fit.py) · [test](round2/chain_pulse_test.py) | P all eight versions /384 | C 383 · 382 · 382<br>F 2 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 0 · 0 | C chained the two facts. Extra depth exposed timing. |
| [CPT](round2/results/CPT/digest.txt#L26) · [plan](round2/pass_marks_CPT.txt) | [Changed all internal links and tested longer paths](round2/chain_time_test.py) | A3 forward whole at tick 8 /96 | C 78 · 71 · 66<br>F 0 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 0 · 0 | The three-link prediction held. Four failed. |
| [CPD](round2/results/CPD/digest.txt#L20) · [plan](round2/pass_marks_CPD.txt) | [Subtracted a whole association layer briefly](round2/trace_parts_test.py) | 3 forward, omit final at end /1,536 | C 517 · 658 · 422<br>F 767 · 769 · 762<br>G 771 · 773 · 769<br>P 772 · 760 · 765 | The largest loss followed the order of use. |
| [CPX](round2/results/CPX/digest.txt#L11) · [plan](round2/pass_marks_CPX.txt) | [Exchanged connections at different times](round2/chain_switch_test.py) | 3 forward live whole /96 | C 83 · 71 · 69<br>F 0 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 0 · 0 | Dependence moved from earlier to later links. |
| [CPB](round2/results/CPB/digest.txt#L20) · [plan](round2/pass_marks_CPB.txt) | [Removed one of two facts for both questions](round2/branch_current_test.py) | 3 forward, last relevant cut /1,536 | C 452 · 34 · 467<br>F 767 · 769 · 762<br>G 771 · 773 · 769<br>P 771 · 710 · 679 | A weaker contribution could decide the answer. |
| [CPJ](round2/results/CPJ/digest.txt#L8) · [plan](round2/pass_marks_CPJ.txt) | [Combined two quieter queries with a third](round2/pulse_vote_test.py) | Direct J cases /192 | C 116 · 96 · 107<br>F 0 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 0 · 0 | Some pairs won together. Balanced controls failed. |
| [CPa](round2/results/CPa/digest.txt#L6) · [plan](round2/pass_marks_CPa.txt) | [Replayed ordinary and cut routes in Circuit Paths](round2/path_desk.py) · [test](round2/path_desk_test.py) | Paired choices reproduced /24576 | C 24576 · 24576 · 24576<br>F 24576 · 24576 · 24576<br>G 24576 · 24576 · 24576<br>P 24576 · 24576 · 24576 | The read-only viewer matched both studies. |
| [CP1R](round2/results/CP1R/digest.txt#L24) · [plan](round2/pass_marks_CP1R.txt) | [Learnt when to answer a chain, including silence](round2/answer_time_fit.py) · [test](round2/answer_time_test.py) | Two links, forward, all variants /96 | C 32 · 64 · 76<br>F 0 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 0 · 0 | Single answers came at valid times. Wrong colours cost the pass. |
| [FP1](round2/results/FP1/digest.txt#L21) · [plan](round2/pass_marks_FP1.txt) | [Released an answer with an identical pulse](round2/fixed_signal_fit.py) · [test](round2/fixed_signal_test.py) | Split B four-step groups /384 | C 383 · 381 · 382<br>F 0 · 8 · 0<br>G 309 · 255 · 290<br>P 383 · 379 · 380 | Both C and P succeeded. P held longer. |
| [CW1](round2/results/CW1/digest.txt#L8) · [plan](round2/pass_marks_CW1.txt) | [Sent words separately into the circuit](round2/word_fit.py) · [test](round2/word_test.py) | All four with correction /384 | C 260 · 242 · 227<br>F 0 · 0 · 0<br>G 1 · 0 · 0<br>P 2 · 0 · 0 | C could bind some words. Wording remained hard. |
| [CW1R](round2/results/CW1R/digest.txt#L409) · [plan](round2/pass_marks_CW1R.txt) | [Changed practice and compared longer training](round2/word_again.py) · [test](round2/word_repeat.py) | Fresh corrected whole /384 | C 326 · 321 · 339<br>F 0 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 0 · 0 | Improved binding. New wording still failed. |
| [CW1O](round2/results/CW1R/digest.txt#L508) · [plan](round2/pass_marks_CW1R.txt) | [Extended unmodified word practice](round2/word_again.py) · [test](round2/word_repeat.py) | Fresh corrected whole /384 | C 333 · 322 · 325<br>F 0 · 0 · 0<br>G 165 · 62 · 12<br>P 69 · 0 · 0 | Longer practice alone was competitive on C. |

### Conversation and pictures with changing connections

| Study | What changed | Measure | Scores | Finding |
|---|---|---|---|---|
| [DW1](round2/results/DW1/digest.txt#L26) · [plan](round2/pass_marks_DW1.txt) | [Learnt language and pen steps together](round2/world_fit.py) · [test](round2/world_exam.py) | Held remembered on short reader | C 64/121 · 51/121 · 63/121<br>G 75/121 · 56/121 · 90/121 | Memorized familiar pictures. Transfer was partial. |
| [DW1R](round2/results/DW1R/digest.txt#L26) · [plan](round2/pass_marks_DW1R.txt) | [Rotated later steps relative to the first](round2/world_revision.py) | Held remembered on short reader | C 0/121 · 120/121 · 2/121<br>G 0/121 · 0/121 · 59/121 | One seed nearly solved it. Two collapsed. |
| [DW1R fresh](round2/results/DW1R/new.txt#L90) · [plan](round2/pass_marks_DW1R.txt) | [Replayed short streams on reader 7600](round2/world_revision.py) | Named pictures on 7600 | C 0/1684 · 1672/1684 · 205/1684<br>G 195/1684 · 0/1684 · 627/1684 | The collapse repeated on a new sample. |
| [DPX](round2/results/DPX/DW1_digest.txt#L9) · [plan](round2/pass_marks_DPX.txt) | [Matched recall with direct requests from one state](round2/world_pictures.py) · [test](round2/world_probes.py) | DW1 new immediate recall /128 | C 61 · 72 · 55<br>G 80 · 58 · 86 | Words could be correct while the pen failed. |
| [DPY](round2/results/DPY/digest.txt#L258) · [plan](round2/pass_marks_DPY.txt) | [Separated first direction from later steps](round2/world_more.py) | DW1R first alone wrong /1,684 | C 1350 · 0 · 786<br>G 0 · 198 · 392 | The first movement accounted for many errors. |
| [PW1](round2/results/PW1/digest.txt#L38) · [plan](round2/pass_marks_PW1.txt) | [Replaced the structured memory with pulse links](round2/pulse_world.py) · [test](round2/pulse_world_exam.py) | Held remembered on short reader | C 51/121 · 69/121 · 59/121<br>F 0/121 · 0/121 · 0/121<br>G 0/121 · 0/121 · 0/121<br>P 0/121 · 0/121 · 0/121 | Long conversations remained brittle. |
| [PW1 third](round2/checks/PW1R/digest.txt#L507) · [plan](round2/pass_marks_PW1R.txt) | [Retested the first pulse model on reader 8100](round2/pulse_local_exam.py) | New pictures from memory | C 51/134 · 81/134 · 78/134<br>F 0/134 · 0/134 · 2/134<br>G 0/134 · 0/134 · 0/134<br>P 0/134 · 0/134 · 0/134 | No model solved the eight held combinations. |
| [PWa](round2/results/PWa/digest.txt#L5) · [plan](round2/pass_marks_PWa.txt) | [Inspected real voltage steps on held visits](round2/pulse_desk_test.py) | Fresh message agreement | C 13/13 · 13/13 · 13/13<br>F 13/13 · 13/13 · 13/13<br>G 13/13 · 13/13 · 13/13<br>P 13/13 · 13/13 · 13/13 | The viewer preserved outputs including errors. |
| [PWE](round2/results/PWE/digest.txt#L8) · [plan](round2/pass_marks_PWE.txt) | [Corrected a drawing and one pet](round2/pulse_edits.py) | A recent, all four /768 | C 27 · 19 · 23<br>F 0 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 0 · 0 | The unchanged name was often lost. |
| [PWX](round2/results/PWX/digest.txt#L12) · [plan](round2/pass_marks_PWX.txt) | [Removed the strongest outgoing path when asked](round2/pulse_select.py) | A, all three updated answers /768 | C 668 · 684 · 747<br>F 0 · 0 · 0<br>G 0 · 0 · 2<br>P 0 · 0 · 0 | Weaker paths together retained many answers. |
| [PWN](round2/results/PWN/digest.txt#L27) · [plan](round2/pass_marks_PWN.txt) | [Added a second name after the first](round2/pulse_names.py) | Dog first, wording 0, P correct /384 | C 31 · 35 · 44<br>F 6 · 11 · 9<br>G 8 · 11 · 15<br>P 6 · 10 · 8 | Another name disrupted the earlier binding. |
| [PWF](round2/results/PWF/digest.txt#L15) · [plan](round2/pass_marks_PWF.txt) | [Separated latest from earlier names](round2/pulse_frequency.py) | PW1 reader 7000 earlier /117 | C 7 · 5 · 15<br>F 2 · 3 · 0<br>G 5 · 7 · 4<br>P 6 · 6 · 8 | Overall accuracy hid a recency problem. |
| [DPXr](round2/results/DPX/DW1R_digest.txt#L9) · [plan](round2/pass_marks_DPX.txt) | [Repeated matched recall on DW1R](round2/world_pictures.py) · [test](round2/world_probes.py) | New immediate recall /128 | C 0 · 127 · 0<br>G 0 · 0 · 64 | Severe variation across seeds persisted. |
| [PWb base](round2/checks/PWb/digest.txt#L5) · [plan](round2/pass_marks_PWb.txt) | [Rebuilt individual currents and replayed PW1](round2/wire_desk_test.py) | Fresh matches | C 13/13 · 13/13 · 13/13<br>F 13/13 · 13/13 · 13/13<br>G 13/13 · 13/13 · 13/13<br>P 13/13 · 13/13 · 13/13 | The display used the original network outputs. |
| [DPA](round2/results/DPA/digest.txt#L7) · [plan](round2/pass_marks_DPA.txt) | [Matched words and remembered steps in DW1](round2/picture_compare.py) · [test](round2/picture_compare_report.py) | Held drawings after 12 turns /128 | C 58 · 67 · 58<br>G 79 · 63 · 86 | Correct descriptions often led to wrong shapes. |
| [DPA DW1R](round2/results/DPA/digest.txt#L33) · [plan](round2/pass_marks_DPA.txt) | [Matched words and remembered steps in DW1R](round2/picture_compare.py) · [test](round2/picture_compare_report.py) | Held drawings after 12 turns /128 | C 0 · 128 · 1<br>G 0 · 0 · 62 | The revised start still collapsed across seeds. |
| [DPA PW1](round2/results/DPA/digest.txt#L59) · [plan](round2/pass_marks_DPA.txt) | [Matched words and remembered steps in PW1](round2/picture_compare.py) · [test](round2/picture_compare_report.py) | Held drawings after 12 turns /128 | C 28 · 53 · 39<br>F 0 · 0 · 2<br>G 0 · 0 · 0<br>P 0 · 0 · 0 | Waiting hurt both descriptions and drawings. |
| [DPT](round2/results/DPT/digest.txt#L10) · [plan](round2/pass_marks_DPT.txt) | [Located the first wrong step in DW1](round2/first_error.py) | First error at a turn or end after 12 messages /128 | C 70 · 54 · 61<br>G 38 · 62 · 34 | Both families often missed a turn or stop despite correct words. |
| [DPT DW1R](round2/results/DPT/digest.txt#L60) · [plan](round2/pass_marks_DPT.txt) | [Located the first wrong step in DW1R](round2/first_error.py) | First error at a turn or end after 12 messages /128 | C 0 · 0 · 30<br>G 67 · 0 · 64 | The first leg itself failed too often. |
| [DPT PW1](round2/results/DPT/digest.txt#L110) · [plan](round2/pass_marks_DPT.txt) | [Located the first wrong step in PW1](round2/first_error.py) | First error at a turn or end after 12 messages /128 | C 83 · 68 · 71<br>F 32 · 65 · 15<br>G 7 · 10 · 112<br>P 22 · 7 · 16 | Where errors started varied across seeds. |
| [PVR before](round2/results/PVR/digest.txt#L7) · [plan](round2/pass_marks_PVR.txt) | [Replay PW1 on two devices](round2/device_replay.py) | Differing replies /1,867 | C 0 · 0 · 0<br>F 0 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 0 · 0 | All states and replies agreed within the stated checks. |
| [PVR](round2/results/PVR/digest.txt#L23) · [plan](round2/pass_marks_PVR.txt) | [Repeat for the local write rule](round2/device_replay.py) | Differing replies /1,867 | C 0 · 0 · 0<br>F 0 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 17 · 0 | P2 also missed both training-state checks. All circuit seeds passed. |
| [PW1R](round2/results/PW1R/digest.txt#L194) · [plan](round2/pass_marks_PW1R.txt) | [Learnt how readily each end changes a wire](round2/pulse_local.py) · [test](round2/pulse_local_exam.py) | Whole visits on long reader 7001 | C 75/967 · 79/967 · 80/967<br>F 0/967 · 0/967 · 0/967<br>G 0/967 · 0/967 · 0/967<br>P 0/967 · 0/967 · 0/967 | All eight core checks passed. Far fewer whole long visits than predicted. |
| [PW1R third](round2/results/PW1R/digest.txt#L742) · [plan](round2/pass_marks_PW1R.txt) | [Retested the local update on reader 8101](round2/pulse_local.py) · [test](round2/pulse_local_exam.py) | Whole visits on long reader 8101 | C 85/969 · 96/969 · 103/969<br>F 0/969 · 0/969 · 0/969<br>G 1/969 · 0/969 · 1/969<br>P 1/969 · 0/969 · 0/969 | Long visits remained unreliable on the new pair. |
| [PWF revised](round2/results/PWF/second.txt#L15) · [plan](round2/pass_marks_PWF.txt) | [Recounted earlier names for PW1R](round2/pulse_frequency.py) | Reader 7000 earlier /117 | C 10 · 16 · 9<br>F 2 · 3 · 0<br>G 5 · 7 · 4<br>P 3 · 1 · 5 | Only 184/2,601 earlier names correct over the four readers. |
| [PWE revised](round2/results/PWE/second.txt#L8) · [plan](round2/pass_marks_PWE.txt) | [Rechecked the corrections after local training](round2/pulse_edits.py) | A recent, all four /768 | C 10 · 25 · 13<br>F 0 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 0 · 0 | The unchanged cat was lost even with both updated answers correct. |
| [PWb](round2/results/PWb/digest.txt#L17) · [plan](round2/pass_marks_PWb.txt) | [Rebuilt individual currents and replayed PW1R](round2/wire_desk_test.py) | Fresh matches | C 13/13 · 13/13 · 13/13<br>F 13/13 · 13/13 · 13/13<br>G 13/13 · 13/13 · 13/13<br>P 13/13 · 13/13 · 13/13 | Tracing the signals left every recorded answer unchanged. |
| [DPA PW1R](round2/results/DPA/second.txt#L7) · [plan](round2/pass_marks_DPA.txt) | [Matched words and remembered steps in PW1R](round2/picture_compare.py) · [test](round2/picture_compare_report.py) | Held drawings after 12 turns /128 | C 92 · 48 · 52<br>F 0 · 0 · 2<br>G 0 · 0 · 0<br>P 0 · 0 · 0 | Words were stronger than drawing. Missed the description mark at the longer delay. |
| [DPT PW1R](round2/results/DPT/second.txt#L10) · [plan](round2/pass_marks_DPT.txt) | [Located the first wrong step in PW1R](round2/first_error.py) | First error at a turn or end after 12 messages /128 | C 31 · 80 · 69<br>F 32 · 65 · 15<br>G 7 · 10 · 112<br>P 17 · 4 · 12 | 347 of 366 first recall errors were at a turn or stop across delays. |
| [PWN revised](round2/results/PWN/second.txt#L27) · [plan](round2/pass_marks_PWN.txt) | [Retested the first name on PW1R](round2/pulse_names.py) | Dog first, wording 0, P correct /384 | C 136 · 34 · 37<br>F 6 · 11 · 9<br>G 8 · 11 · 15<br>P 4 · 0 · 7 | The first name fell from 4,608/4,608 alone to 654 once the second arrived. |
| [PVS](round2/results/PVS/digest.txt#L6) · [plan](round2/pass_marks_PVS.txt) | [Compare copied and full picture questions](round2/replay_scores.py) · [test](round2/replay_scores_report.py) | Batches above tolerance /64 | C 0 · 0 · 0<br>F 0 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 17 · 0 | P2 missed this check without changing any drawn answer. |
| [PVS edits](round2/results/PVS/digest.txt#L6) · [plan](round2/pass_marks_PVS.txt) | [Compare the 24-turn name questions](round2/replay_scores.py) · [test](round2/replay_scores_report.py) | Batches above tolerance /3 | C 0 · 0 · 0<br>F 0 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 0 · 0 | All matched at the registered tolerance. |
| [PVS names](round2/results/PVS/digest.txt#L6) · [plan](round2/pass_marks_PVS.txt) | [Compare two-pet questions in double precision](round2/replay_scores.py) · [test](round2/replay_scores_report.py) | Batches above tolerance /6 | C 0 · 0 · 0<br>F 0 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 0 · 0 | All double precision checks passed. |
| [PVS single](round2/results/PVS/digest.txt#L6) · [plan](round2/pass_marks_PVS.txt) | [Repeat the two-pet check in single precision](round2/replay_scores.py) · [test](round2/replay_scores_report.py) | Changed replies /288 | C 0 · 0 · 0<br>F 0 · 0 · 0<br>G 0 · 0 · 0<br>P 0 · 37 · 0 | P2 disagreed on 37. This was the auxiliary precision. |
| [BN1 adjacent](round2/results/BN1/digest.txt#L12) · [plan](round2/pass_marks_BN1.txt) | [Ask right after each naming](round2/binding_fit.py) · [test](round2/binding_eval.py) | After correction, named answers /768 | C 370/768 · 377/768 · 381/768<br>F 42/768 · 124/768 · 91/768<br>G 0/768 · 0/768 · 0/768<br>P 0/768 · 5/768 · 0/768 | No complete pairs. C got 1,122 latest names right and only six earlier ones. |
| [BN1](round2/results/BN1/digest.txt#L64) · [plan](round2/pass_marks_BN1.txt) | [Delay questions until all names given](round2/binding_fit.py) · [test](round2/binding_eval.py) | After correction, named answers /768 | C 73/768 · 163/768 · 120/768<br>F 0/768 · 0/768 · 0/768<br>G 0/768 · 0/768 · 0/768<br>P 0/768 · 0/768 · 0/768 | Earlier answers improved, latest fell. All families still missed every mark. |
| [PWX revised](round2/results/PWX/second.txt#L12) · [plan](round2/pass_marks_PWX.txt) | [Removed the largest outgoing path on PW1R](round2/pulse_select.py) | A, all three updated answers /768 | C 600 · 705 · 683<br>F 0 · 0 · 0<br>G 0 · 0 · 2<br>P 0 · 0 · 0 | Keeping one exit gave zero. Eight inputs per receiver retained more than eight exits per sender. |

<!-- last line of seed index -->

## PWX repeated · Let multiple signals reach the same cell

[All 12 revised models](round2/results/PWX/second.txt) ·
[What the restrictions do](round2/PULSE_WORLD.md#does-keeping-only-the-strongest-path-work).
On recent edits the intact circuit answered all three questions
760 / 728 / 713 times out of 768. Retain just the strongest outside
contribution from each cell, and each score falls to 0. Remove
that one instead, and 600 / 705 / 683 survive. The eight strongest
inputs per receiver beat the eight strongest outputs per sender
in each seed on all three panels. Leaving all signals intact during
the question beat either eight-signal restriction. Only X and Y
passed on A. No transfer mark passed.

## BN1 · Moving the question changed which name was lost

[Scores](round2/results/BN1/digest.txt) · [Ava for the dog, cat and unnamed sister](round2/results/BN1/examples.txt#L5)
· [Lessons and controls](round2/PULSE_WORLD.md#what-happened-when-the-question-moved).
Across 24 fits none of the four families passed a mark. With
adjacent questions, C got the most recently changed role right
368 / 376 / 378 times out of 384 and the earlier one 2 / 1 / 3.
Delayed questions gave 9 / 87 / 36 latest and 64 / 76 / 84 earlier.
Changing lesson order did not preserve both. The unknown question
was always penultimate during practice. Treat the transfer failure
as evidence about these lessons, not a limit on all circuits.

## A second named pet changed the answer

[Matched histories](round2/PULSE_WORLD.md#which-name-can-still-be-read)
· [Every seed and condition](round2/results/PWN/second.txt).
The revised circuit remembered the first name in all 4,608 cases
after a picture and greeting, but only 654 after hearing a second
name. Correct the second and the first drops to 122. Correct the
first instead and it rises to 4,496. No PWN mark passed. The
[replay check](round2/results/PVS/digest.txt) passed in C, F and G.
One changing-link GRU still failed. The bad scores did not change
any picture choice, though its separate single precision check
changed 37/288 name answers.

## What a change at each end of a wire did

[PW1R, including the matched controls](round2/PULSE_WORLD.md#what-the-local-multiplier-changed).
The circuit learned six extra coefficients per cell controlling how
easily its wires should change. Its persistent state stayed at 80
voltages and 6,400 temporary connection values. All three seeds
passed all eight core tests on all three pairs of readers. The
previous C1 miss on revised pictures rose from 473 to 500 of 530.
There is no free choice of reading time. The word interface,
four ticks and reply clock are supplied. This tests a small typed
world with pen steps. The B1 desktop exam remains separate.

Long visits entirely right rose from 768 to 840 of 8,703. I had
predicted the longer-session requirement would pass. It missed,
as did unfamiliar drawings and the required improvement over PW1.
The plain GRU got 2 of 8,703. One changing-link GRU failed the
[replay checks](round2/results/PVR/digest.txt) and the family missed
immediate drawing, which I expected to pass. F and G forecasts held.
[PWb](round2/results/PWb/digest.txt) reconstructed 665,600 signals
in each C and F run within tolerance and preserved replies in all
controls. This is a display check. All 36 morning prompt files for
the four world designs matched the 129 restart histories.

[Name order](round2/results/PWF/second.txt). C got 11,815/12,309
when one role had a name and 2,021/2,388 for the last named of
several. For an earlier one, only 184/2,601. It substituted the
latest name 1,430 times. A gap of just two to five turns still
gave only 82/873. The short-gap difference K held unexpectedly.
[Separate corrections](round2/results/PWE/second.txt) gave C
2,203/2,304 changed dogs and 2,303/2,304 drawings, but only
50/2,304 unchanged cats on A. All four answers came together
just 10, 25 and 13 times out of 768. G got zero each seed.
My predictions that T and M would pass on A were wrong. No
family passed any PWE panel.

[Matched pictures and first mistakes](round2/LEADS.md#the-same-corrected-pictures-after-learning-when-to-write).
C got the first leg right in 768/768 held drawings, completed 402
from memory and 456 when the full name was supplied. 347/366 first
mistakes from memory happened at a turn or the end. Repeating the
words rescued 145 drawings and spoiled 91. The W prediction missed.
Only the T boundary prediction earned a positive DPT result. All
9,216 held triplets are available to inspect, across four studies.

## Can the pulse models repeat their answers on a different device?

[Device comparison](round2/PULSE_WORLD.md#pvr-the-two-stopped-pw1r-reads).
Twenty-three of 24 repeat the final training state within tolerance
on CPU and GPU. Every one of those 23 also gives identical replies
to 1,867 messages on both devices. PW1R P2, a GRU with changing
links, fails both checks and changes 17 replies across 11 histories.
I expected the GPU check to pass and was wrong. All circuit runs
passed. This measures repeatability. A wrong reply can also repeat.

## The right words and first step can still produce the wrong shape

[Per-shape comparison](round2/LEADS.md#where-an-unseen-picture-breaks)
· [DPA counts](round2/results/DPA/totals.txt). In 92 of 96 tests
of a held big upward line, DW1 C produced the six required upward
steps, then turned into a corner or zigzag. In 35 of 96 tests of
a big right square it stopped one leg early with a right hook.
Both shapes scored 0/96 from memory. The GRU got 72 and zero
respectively. We asked the same state for words, recall and the
named drawing separately. Giving the complete description again
helped on average but cost all 25 successful zigzag recalls.

The three familiar states, averaged or combined by hand, did
not reliably repair the gap. Nor did combinations of the later
drive or output scores. I wrongly expected the GRU on DW1 and
the circuit on PW1 to clear the held-description and drawing
split mark. No new training or changes to the original grades.

## One pressure setting can hide a learned action

[The matched test](round2/results/B1v/digest.txt) shows why looking
only at an isolated skill or a final visit count is risky. The
circuit moved after speech but left no ink in the unaltered
condition. On both screen sets a change of **one number** to its
starting value recovered the isolated rate to two decimal places.
Move that number in the opposite direction, from speech to rest,
and the circuits all failed. The corresponding GRU did not reliably
trace at rest. I expected the pressure contribution to exceed half.
The highest C value was below 0.382. The original action failure
remains, since the [experimenter cleared the number](round2/LEADS.md#one-scalar-concealed-an-intact-skill).

[The CP1 viewer](round2/CASCADE.md#cpa-inspect-the-question-and-its-competing-paths)
also [reproduced](round2/results/CPa/digest.txt) all 744,192 choices
from the three-link and mixed-question panels on the twelve models.
This tests the local calculations. Replaying an error counts as a
match, with no new credit for accuracy.

## Typing what the circuit remembers

[All K2 tests](round2/results/K2/digest.txt) · [mechanism, settings
and scores by seed](round2/LEADS.md#3-what-tapping-means).
The same hand now learns a letter or silence per 20 ms from its
own temporary word memory. It types ordinary pairs of names and
repetitions perfectly on new values. Longer names, 10–12 letters
after practising 4–8, gave 171 / 192 / 183 complete pairs of 192
against 9 / 192 / 192 for G. Both required connections between
neighbouring positions. Erasing the word matrices made the
ordinary typing requests silent. A correct sequence followed
by an extra tap is wrong.

I expected C to fail on length and the click plus text action,
and both to fail on repeated letters and quiet periods. They
passed those checks. Both missed the new wordings and the
comparative advantage rule. The system only received two explicit
requests in a private application. This is an extension of J2R
after the final exam. Earlier help and the sixteen-position
alphabet representation remain. It changes no B1 score.

## Final companion exam

[B1](round2/results/B1/digest.txt) passed **five of nine** gates
for the circuit and **two** for the matched GRU. All three seeds
must pass. These are the actual final J2R models with the B1
state extension. [Measurements by seed](round2/results/B1/observations.txt)
· [Practice and package checks](round2/results/B1/practice.txt)
· [Pass marks](round2/pass_marks_B1.txt).

| Gate | Circuit | GRU | Circuit on the test |
|---|---|---|---|
| S short facts and prior language | Pass | Miss | Remembers, corrects, keeps another fact and declines unknown ones. |
| L long conversations | Miss | Miss | All eight right on 19, 32, 16 of 128 new wordings. Needed 64 per seed. |
| T follow-ups | Pass | Pass | Named the subject on 80%, 73%, 77%. Only 17, 16, 10 of 234 replies matched the reference exactly. |
| J words and hand | Miss | Miss | All 384 familiar targets on each run. Seed 2 lost 5.128 points of follow-ups against the five-point limit. |
| P pointing and stopping | Pass | Miss | 1,152 of 1,152 targets reached, 1,151 stopped within one pixel. |
| E tracing from pixels | Pass | Miss | In isolation, 98.08%, 98.36%, 98.35% started and finished. The second sample also passed. |
| D named shapes and pictures | Pass | Pass | 640/640 shapes each, then 163, 181, 192 of 192 twelve-stroke pictures. Known parts. |
| N remembering overnight | Miss | Miss | The circuit passed the full set of nights only on seeds 2 and 3. |
| U continuous session | Miss | Miss | After a dog name and a colour correction, 0% of displayed strokes were started and finished, in both samples. |

**The combined visit has two different measurements.** The six
later outcomes all worked in 114, 119, 127 of 128 visits and
110, 121, 128 on the fresh repeat. The trace immediately before
them is graded separately. It needs 90% and got zero. Counting
only the six would have hidden the most severe failure.
The desktop trial sends no real operating-system inputs.

I expected C to miss short facts and drawing. Both passed.
I expected G to pass pointing and miss follow-ups and drawing.
All three predictions were wrong. Other main forecasts held.
A topic word alone can earn the T mark. Some other language
in these visits was incoherent. The unpractised picture
problem is a separate measure in the small pen-step world.

## Leads for Claude · 16 December in Sydney

* **Two different 960s.** In the [original O1](round2/results/O1/digest.txt)
  each circuit drew 320/320 direct requests **and** 320/320 from a
  history with a correction. That was the model that lost old visits.
  [O1R](round2/results/O1R/digest.txt) retained 320/320 direct per seed
  but only **320, 32, 6** with a correction.
  These are new arrangements of known shapes. They give no reason to
  expect a new shape from its name alone. [M1R](round2/results/M1R/digest.txt)
  did compose familiar components into withheld twelve-stroke pictures,
  192/192 per seed, including new forms. Both GRUs and circuits did it.
* **Earlier skills recovered.** [Exact old visit counts](round2/HISTORY.md#speaking-drawing-and-acting)
  for the same three seeds went from 108/128/124 per 128 at Q1R
  to 0/21/1 at O1, then **108/128/124 at O1R**. Freezing the
  old weights alone had failed. [The revision](round2/pass_marks_O1R.txt)
  taught the competing drawing drive to stand down, included old
  messages during practice and loosened saturated page addresses.
  It also damaged recall of the other shape. On a fresh [OY replay](round2/results/OY/digest.txt),
  changing only the strength of the two opening writes restored
  320/320 on each seed. Applying the intervention only to the
  correction left 320/32/2. An examiner supplied the timing.
* **[Tapping](round2/results/K2/digest.txt) is typing.** A copy of
  J2R learnt a character or silence every 20 ms. The circuit clicked,
  released and typed the exact name 1,126/1,152 times. The GRU did so
  212 times. Both stayed silent on all 3,456 quiet histories each.
  With unfamiliar wording the circuit got both names right in only
  314/576 pairs, the GRU in 343. [How the memory was tested](round2/LEADS.md#3-what-tapping-means).
* **[Temporary connections](round2/CASCADE.md) work on some tasks.**
  In [CP1](round2/results/CP1/digest.txt) two associations gave
  1,147/1,152 complete groups versus 2 fixed and 0 on both GRUs.
  [The causal check](round2/results/CPB/digest.txt) showed the
  quieter of two contributions was sometimes indispensable.
  [PW1](round2/results/PW1/digest.txt) on its original two reader pairs
  got 87.95% of told replies on short visits right, but just 8.75%
  of long visits entirely right. Look
  at [which name was last](round2/results/PWF/digest.txt).
  On the [revised model](round2/PULSE_WORLD.md#does-keeping-only-the-strongest-path-work),
  the strongest exit alone never gave all three updated answers.
  Dropping just that exit kept 1,988 of 2,304 triples. The weaker
  paths together are worth preserving.
* [Round two billing](round2/COSTS.md) includes the idle period and
  separates the first invoice from the owner's second-round cap.

## What if the quiet branch has the answer?

[Each history now gets two questions](round2/CASCADE.md#cpb-does-the-question-select-one-fact).
We took away exactly the same contribution from both. In a
three-step chain, only one question needed that final fact.
At the end there were 7,316 cases where only that question went
wrong and just ten where only the other went wrong. The circuit
had 96.3% correct with both contributions present. Removing the
needed one left 20.5%. Removing just the other left 99.8%.
Every answer was counted, including the original mistakes.

I'd expected the necessary current to be larger on most of the
shorter problems. It missed the 80% line even on two links.
[Single-fact counts](round2/results/CPB/digest.txt) also show
the longer route was more selective than I expected. The last
component was weaker on 3,621 of 9,216 questions. In 2,593 of
those the answer was correct, failed when the weaker component
was removed and stayed right without its stronger rival. This
last intersection is descriptive and was added after grading.
These are pieces of memory from different exposures. Each piece
can involve many cells and wires. The distinction matters for
any design that keeps just the strongest signals. The fixed
circuit and both GRUs missed the accuracy marks.

## Does the circuit attend to the relevant part of an earlier signal?

[The wire update can be expanded exactly](round2/CASCADE.md#an-exact-connection-to-attention).
A receiver gets a contribution from an earlier event in proportion
to how well the old change in activity matches what is being sent
now. The weights depend on both endpoints and on everything the
wire has experienced since. There is no stored list of past inputs.

[We rebuilt these contributions](round2/results/CPD/digest.txt)
with the temporary wires held fixed once the facts were in.
Every answer matched the original control. Then we removed one
part at a time for three updates. On three-link problems the
circuit got 96.3% right before removal. Suppress the first
association at the start and accuracy fell to 49.3%. Suppress
the middle one there and it stayed at 97.0%. In the middle of
the answer the middle association became critical, giving 52.5%
without it. At the end omitting the last one gave 32.9%. All
these effects held with presentation order reversed. Each step
could also be influenced by the other parts.

This uses the same held problems as CPX. The fixed circuit and
ordinary GRU lack the equivalent temporary contribution. The GRU
with the same amount of live state stayed near half correct. None
of the three controls got a whole three-link group right. These
are changes to a measured part of the memory during an experiment.
The deployed update has no access to those labels or a timer.

## Can two weaker signals beat one strong one?

[Sometimes](round2/results/CPJ/digest.txt). Imagine two address
signals at 0.65 each for green, one at 1 for blue. We supply a
single pulse and rescale its total strength to one. The model has
only ever practised one address at a time. On direct associations
the circuit got all individual choices right in every world. In
398 of 576 worlds the blue signal beat both green ones separately.
In **319** of those, the two green signals together won. In **239**
the louder one won again under both ways to split the weaker
votes between two different colours. Each comparison is on the
same inputs apart from the specified switch. Actual colours and
order varied. Neither GRU nor the fixed circuit passed any mark.

Adding up the three separate answer scores afterwards would
also have solved 213 of those 576 strict cases. The two procedures
[disagreed on which cases](round2/results/CPJ/ratios.txt).
It would be a mistake to infer a new kind of arithmetic from
the count alone. The outcomes involve many internal connections.

With two links, strict success fell to 159 and 107 in the two
orders. Keeping the number of facts of each colour constant
by using a fourth unasked address gave 58 and 49. That is more
addresses than the model has practised, and even some single
queries failed. We cannot yet say whether the agreement effect
is independent of how often a colour appeared.

## One model from an evening to the following morning

[The longer visit](round2/results/B1c/digest.txt) surprised me.
The circuit completed 120, 120 and 113 of 120 visits, the GRU
0, 2 and 2. Each trial paired a new name with a corrected colour,
a button click and a named shape. Every click had to release on
the intended local application control. After the picture it
had to answer both questions exactly. Then it slept and restarted
in a new process with only changed weights. Point to the corrected
favourite, then say both facts again. No motion during seven
quiet messages. Changing a single word in the earlier correction
had to change the morning target on otherwise identical screens.
The circuit completed both visits in 175 of 180 pairs.

| Counts across 360 visits | Circuit | GRU |
|---|---:|---:|
| Correct evening click | 360 | 80 |
| Named shape made | 360 | 295 |
| Correct morning point | 360 | 277 |
| All required actions and replies, allowing quiet motion | 353 | 61 |
| Every requirement including stillness | 353 | 4 |

These are generated messages, ten learned shapes and simulated
screens. A person supplies the event boundaries, screen changes
and the time for sleep. The circuit learns its actions from the
earlier teachers. Only its own slow weights carry the changes
overnight. We checked four exact fact replies. Other replies were
recorded. When asked to draw a heart in the [first example](round2/results/B1c/B1c_C1_result.json)
C1 made the heart but said “What should we can help us today.”
A successful visit does not certify conversational fluency.

[Saving the entire state](round2/results/B1s/digest.txt) after
four movement steps preserved all 288 tested continuations in
both families combined. Swapping the saved states moved the
names. Clearing them erased the answers. Original successful
clicks in that test were only 116 and 108 of 144 respectively.
The wrong movements resumed exactly too.

[The harder picture repeat](round2/results/B1x/digest.txt)
reduced C from 536 to 379 whole pictures in 576 reworded requests,
G from 556 to 429. On the second test asking for two unnamed
shapes after a correction gave C 320, 32 and 4 complete drawings
out of 320. One excellent run would misrepresent that ability.

## One voltage pattern can release different answers

[The signal itself](round2/results/FP1/digest.txt) was the same
on every trial. Three identical negative inputs for one tick.
Give the question first, then wait. All six answers must be
right on the signal and all six must be silent without it.
Only the output three steps after the signal was scored.

| Delay | Circuit | Fixed links | GRU | GRU with changing links |
|---|---:|---:|---:|---:|
| 4 | 1,146 | 8 | 854 | 1,142 |
| 16 | 991 | 1 | 655 | 1,119 |
| 32 | 354 | 0 | 192 | 973 |
| 96 | 5 | 0 | 1 | 361 |
| 16 with a new fact halfway through | 136 | 0 | 81 | 495 |

Out of 1,152 groups on previously unpractised codes. The two
models with 6,480 changing numbers did best. I underestimated
both GRUs. The equally stateful GRU also passed the 32-step test.

With four steps between question and signal, changing the voltage
history moved the question to the donor in 1,144 complete groups.
Exchanging the connection histories moved the facts in 943. In
each case the opposite exchange gave zero complete donor groups.
After draining all voltages, the signal alone could not reconstruct
even one complete group from the links. It can request an answer
from an active circuit. It cannot load a thought by itself.
The code, voltage pattern, query and reading time are supplied.
Each model had a single final colour or silence target, with no
labels telling it what to keep where.

## A moving boundary inside the circuit

Think of three associations, A means B, B means C and C means
green. These are fresh codes. [During the answer](round2/results/CPX/cuts.txt)
we substituted the entire temporary link memory from a world
where only one layer was different. Everything the model heard
after the switch was identical, including the question. How
often did it give the other world's answer?

| Time of exchange | First link differs | Middle differs | Last differs |
|---|---:|---:|---:|
| Before the question | 94.0% | 97.1% | 96.7% |
| After two quiet steps | 5.1% | 96.3% | 96.8% |
| After five quiet steps | 3.0% | 3.7% | 90.6% |
| After seven quiet steps | 3.1% | 3.0% | 12.3% |

9,216 paired presentations in each cell. Each seed and both
directions passed independently. These are donor matches among
all cases. The two worlds can also differ in the original
model's mistakes. The voltage-only exchange is the other side
of the same pairing. It is a check on the procedure.

[All marks](round2/results/CPX/digest.txt) survived keeping
the connection memories fixed after the facts, except that the
exchange itself substitutes a donor. The ordinary circuit got
447 of 576 groups perfect at three links and 424 with writing
disabled while answering. The fixed circuit and both GRUs got
zero whole groups. Freezing a matrix after learning the current
facts differs from never giving it any way to change.

Our best evidence so far for a pulse consulting new facts in
sequence. It need not rewrite the connections while answering.
We changed a whole matrix, so we cannot name one wire for each
association. No extra training, teacher or memory outside the
model in ordinary operation. This remains a coded task with
a supplied reading time, no measured claim of chaos or human
reasoning.

## The position of a typing mistake matters

[Four roles with one updated name](round2/results/B1t/digest.txt).
Both got every one of 2,304 clean questions exactly right,
including when all four were asked in a row. Swapping letters
in a word framing the question gave 2,274 correct in C and 2,304
in G. Swapping letters in the role itself gave only 270 and
323. Neither got a whole group of four right, even with a second
set of less restricted names.

The new role spellings were all outside the vocabulary. On the
first set, each sent exactly the same dictionary signal through
the part that chooses an address. The two spelling matrices
could offer at most two of the four correct names in any one
group. The raw letters still differed elsewhere. This isolates
an interface limit shared by both models. It does not tell us
how many names they could store or how other typos will behave.

## Which part of a conversation loses a fact?

The [new book](round2/results/B1f/digest.txt) keeps the same
values in matched conversations. Changing only the initial
statements reduced all-eight sessions from 377 to 169 of 384
for C, the largest loss on each run. The GRU went from 368 to
193. Changing just the question passed on both, contrary to my
forecast. In the first C conversation it correctly acknowledged
a new favourite food, then answered “I don't know” when asked
what the speaker liked to eat. The same value worked with
familiar phrases. All forms new gave C 2,523 of 3,072 replies
exact and finished, G 2,539, yet only 67 and 87 sessions got
all eight facts right by the original rule. It is much easier
to be right most of the time than trustworthy for a whole visit.

[Cold mornings](round2/results/B1n/digest.txt) answer a separate
question. Give the model its own activity sums at bedtime, change
only its slow weights, close it, and start a clean process without
the sums, messages or live memory. The original weights alone got
zero of 768 familiar items in both families. The changed circuit
got 746, the GRU 715. The first morning with held wording gave
1,252 and 1,360 of 1,536. On the second morning C kept 339 of
384 old answers and took 371 changes. G kept 304 and took 359.
One C group kept 22 of 32, short of the minimum of 23. Group
averages would conceal that failure and the weaker seeds on new
phrases. Both families fail the full test. The designated sleep
boundary and weight update are designed parts of one model.
Neither a fact list nor live conversational state goes through
the restart. The extra daily activity measures are part of state.

## How long does a thought need?

The answer changes even after the question has ended. On [new
three-link problems](round2/results/CPT/digest.txt), practising
only one and two links, the circuit gave 4,265 of 9,216 correct
answers at five ticks and **8,932 at eight**. Change either
branch, either intermediate link or the final assignment. At
eight steps it got all 16 right together on 434 of 576 paired
presentations. None of the three controls got a complete group.
The fourth link proved harder than I predicted, 14,806 of 18,432
individuals and just 27 of 576 groups at eleven. At five and six
links no full groups survived the predicted delays.

Keep the same eight facts in memory and ask from four different
starting points. The predicted reading times of 2, 5, 8 and 11
gave 91.13% across presentations. Even picking the best single
time in hindsight gave 62.94%. Scheduled accuracy in the fixed
circuit, GRU and equally stateful GRU was 52.35%, 50.41% and
51.24%. Still a miss. The four-link questions fell below the
85% requirement, and only 23 of 576 complete presentations
succeeded on every starting point and swap. These are paired
descriptions. Every seed and direction had to pass independently.

The researcher supplies the signals, codes and reading times.
One colour label at five steps in training. No intermediate
teaching, second model or external memory. The result is evidence
for more processing inside the circuit after a pulse. It leaves
open when the model would choose to speak.

## Can I stop it once it starts?

[Often it continued](round2/results/B1i/digest.txt). Take the same
history and branch just after motion begins. Ask once to click,
once to point only. These are counts of pairs out of 576, both
actions required. A stop must leave the hand completely still.

| During movement | Circuit | GRU |
|---|---:|---:|
| No further message | 547 | 543 |
| Familiar stop | 185 | 0 |
| Stop in new words | 220 | 0 |
| Explicitly repeat the action with a new colour | 428 | 457 |
| Correct just the colour | 1 | 2 |

The familiar stop prevented presses in the GRU's moving test,
but the hand kept moving. The circuit still pressed in 65 of
the 547 pairs that worked without interruption. Interrupting
during a wait gave different results. A familiar stop worked
on 195 pairs for the circuit and 461 for the GRU. The colour
correction alone worked on zero in both. Neither passed any
mark across the three seeds on both timings. No added stop
handler, automatic release or system input.

## Can the laptop run the final model?

[Yes, in the private desktop test](round2/results/B1p/digest.txt).
Across 320 actions on each of three displays per model, every
movement step finished within 20 ms. The slowest took 18.265 ms.
This includes sensing and drawing. It excludes repainting the window
and computing the answer to a message. C1 took 31.93 ms to process
one request. These are short CPU measurements on a single computer.
The original state and actions survived packaging, perturbing the
new daily statistics and resuming from a pause. Passing this check
does not tell us how many of the answers were right.

## Revised click lesson and a limit on trust

[J2R](round2/results/J2R/digest.txt) broadened the messages,
gave extra weight to movement in darkness and rehearsed the
previous model's response to earlier requests. Both families
kept the tested earlier skills. This includes the weaknesses
they inherited. A circuit got an entire visit right 360 times
out of 384 across seeds, up from 338 before the lesson. The GRU
went from 241 to 249, including a seed with no whole visits.

The circuit passed familiar requests and changed controls, and
swapping the new hand state changed the action. [Two examinations](round2/results/J2R/fresh.txt)
still show mistakes. Out of 576 each time, C clicked correctly
552 and 550 times with familiar words, and 554 and 547 after
a long wait. The GRU got 544 and 540, then 128 and 109. C still
moved too early in the wait on one seed. In the fresh test, both
models stayed still in every one of 576 explicit prohibitions,
but both sometimes pressed at the wrong place when asked to
click. The circuit released on the wrong control 5 and 3 times,
the GRU 27 and 31. No system actions were sent.

These tests use a designed eye, hand, task vocabulary, pressure
output, simulated position and a motor demonstration at every
practice step. The teacher supplies earlier drives for rehearsal.
The model has to use the words and the pixels to decide whether
to press. The button code scores the release. It never corrects
the choice. The expected improvements across the whole test did
not arrive. [All wrong predictions](LOG.md) remain on record.

## CP1 · Can one pulse combine two things it learnt a moment ago?

[Results](round2/results/CP1/digest.txt) ·
[How the eight tests work](round2/pass_marks_CP1.txt). Think
"A leads to B" and "B is green". There are other codes leading
elsewhere. Ask for A, then independently test the other starting
point. Swap the first links, swap the colours or do both. A group
counts only with every answer right. All identifiers are new.
The model sees a fixed pattern of 12 signs for each identifier,
not the English in this example. The last colour is the sole
training target. One step per fact and a quiet tick after each.
A question arrives once. Earlier replies cannot feed back. The
experimenter reads the output after five quiet steps.

| Whole groups out of 1,152 at five | Circuit | Fixed | GRU | GRU with equal live state |
|---|---:|---:|---:|---:|
| One link, four answers | 1,149 | 283 | 14 | 42 |
| Two links, eight answers | 1,147 | 2 | 0 | 0 |
| Two links, colours first | 1,145 | 4 | 0 | 0 |
| Two links, three branches | 1,092 | 0 | 0 | 0 |
| Same, colours first | 1,069 | 0 | 0 | 0 |
| Three links | 72 | 1 | 0 | 0 |
| Three links, colours first | 32 | 0 | 0 | 0 |

The ordinary two-link circuit got 9,209 of 9,216 individual
answers in forward order and 9,204 in reverse order. The plain GRU
got 4,606 and 4,626. A single error loses the whole group. On the two-link questions,
swapping only the link histories between paired stories moved all
eight answers to the donor in 1,126–1,148 groups depending on
order and which fact changed. Swapping voltages alone never
moved the entire group. The model may do some of the work before
it sees the question. This test cannot tell us when it follows
each link.

**What I got wrong.** The circuit also passed both three-branch
checks and the margin over both GRUs. These were the only wrong
forecasts. C has 15,443 learned numbers, F the same, G 15,315,
P 15,564. C and P keep 6,480 values across events. F has 80, G 58.
No selection of a model or readout time. On three links, never
practised, C got **984 and 999** complete groups at eight ticks.
This later observation leaves the five-tick failures in place.
It leads to a new test with the same weights.

## PWX · What has to travel between cells?

[Full record](round2/results/PWX/digest.txt) · [How the cuts work](round2/PULSE_WORLD.md#pwx-which-messages-need-several-paths).
Give the model a dog's name, a cat's name and a picture. Correct
the dog and picture. From that same state separately ask for the new
name, the picture in words, and the picture in pen steps. Count a
case only if it gets **all three** right. One extra question checks
that the other pet was still there. All use the ordinary four ticks.
This is the PW1 result, with 2,304 cases in each column.

| Signals allowed during the question | Recent edits | Early edits | Recent, new picture |
|---|---:|---:|---:|
| All | 2,212 | 1,560 | 1,255 |
| Strongest outside exit per sender | 0 | 0 | 0 |
| All except that strongest exit | 2,099 | 531 | 1,013 |
| Strongest eight exits per sender | 89 | 0 | 22 |
| Strongest eight inputs per receiver | 1,752 | 77 | 785 |
| Eight random inputs per receiver | 0 | 0 | 0 |

For recent corrections the same eight-per-receiver choice got
456, 660 and 636 cases. The eight-per-sender choice got 5, 32 and
52. Both use 640 outside contributions per step. The allowed senders
change with the signals. No extra state feeds the answer. This
difference is descriptive. It makes selecting at the receiving
end worth testing in a new design. It does not tell us that an
eight-way network could learn the whole task.

The time of the cut matters. Silencing every outside signal
**only during the two corrections** still left 2,039 successes
on recent edits. The cells still see the message. Their joint
activity can change a wire even when its contribution to the
current voltage is set to zero. The same cut **only when asking**
left zero. The ordinary three-answer score counts 2,212 but just
69 also recalled the unchanged cat. A powerful response to the
newest event does not ensure the other fact survives.

On recent edits the corresponding intact counts for fixed
circuit, GRU and GRU with equal live state were 3, 6 and 0.
They have little to lose under the cuts. Only the circuit passed
the R and Y comparisons. I expected I as well. Removing the biggest
incoming contribution damaged the name more than predicted in two
seeds. Every other miss was predicted. No family passed any of the
stricter comparisons on early edits or new pictures. These groups
share contexts and are not independent users. The cuts use the
known correction positions, route rankings and intervention clock
outside inference. No new assistance, fit or ordinary score.

## Follow the same connection across a message

[Open Circuit Wires](round2/Circuit%20Wires.cmd) locally. It uses the
actual PW1 model. Pick a receiving cell and a numbered sender, then
step from Pulse through +3. Changing to **Largest outside** lets a
different sender win at each step. [The first check](round2/checks/PWb/digest.txt)
found identical replies and final states with the display on or off
in all twelve packages. It shows current contributions, including
ones with opposite signs. The display keeps no transcript on disk.
This is a measurement tool, with no extra training or ability credit.

## PWN • A second name, even without a correction

[Tests](round2/pass_marks_PWN.txt) · [All counts](round2/results/PWN/digest.txt)
· [First examples](round2/results/PWN/digest_examples.txt)

C could retrieve the first pet's name after a picture. Saying
another pet's name made the first one hard to use immediately.
Either pet could be first. Both wordings, orders and all seeds
are included in these counts out of 4,608. All queries were
independent continuations of the current state.

| Correct first name | Pulse C | Fixed F | GRU G | GRU with wires P |
|---|---:|---:|---:|---:|
| After the first name alone | 4,608 | 123 | 525 | 99 |
| Picture then greeting | 4,602 | 117 | 120 | 107 |
| Another pet's name | 453 | 121 | 113 | 102 |
| Then correct the second | 120 | 113 | 98 | 101 |
| Instead correct the first | 4,418 | 136 | 478 | 142 |

When the second pet was named, **2,160 errors** on C were answers
about the right pet with the other's name. The first animal's name
was right 226 times with dog first and 227 with cat first. The two
question forms gave 222 and 231. When we corrected the first animal,
the other fell to 170. Even when we had only ever named one, just
3,000 out of 4,608 questions on the untold animal got the right
refusal. None passed all required seeds for any mark. I wrongly
predicted A F Y for the circuit. F and Y both require the
single-animal control including successful refusals.

**Was it gone?** We estimated the effect of telling the second name
in a separate matched history with a different first name. Reversing
that effect on the connection histories let C give the first name
2,821 times, versus 453 unassisted. Both members were right in
952 of 2,304 pairs, still below our threshold. After an extra
correction only 170 individual answers were recoverable this way.
Some information had survived the second name. A missed answer
cannot tell us whether all traces are gone. The intervention is an
offline diagnostic and takes help unavailable to the real model.

No new learning or additional teaching signal. We used
the 12 PW1 models, fixed vocabulary, message clock and scoring as
before. Twenty neutral messages precede each story. Every test
extends beyond practice length. I reran all arms in double precision
after the first single-precision replay discrepancy. Across all
ordinary and altered replies 18 of 737,280 differed between precisions,
10 F, one G, seven P and none C. Direct and staged high-precision
replay matched on the checked tokens.

## PWF • Give the first name again

[Recorded answers by timing](round2/results/PWF/digest.txt) ·
[Practice reconstruction](round2/pulse_frequency.py)

The cat failure showed up in the ordinary conversations too. Across
the original two pairs of readers and three runs, here is accuracy
on all name questions about somebody previously mentioned. Answers
require the whole correct line.

| Model | Only named role | Multiple, latest role | Multiple, earlier role |
|---|---:|---:|---:|
| Pulse C | 94.56% | 87.65% | **7.92%** |
| Fixed F | 2.32% | 2.89% | 2.31% |
| Plain GRU G | 5.83% | 3.64% | 2.35% |
| GRU with wire memory P | 2.19% | 2.35% | 2.88% |
| DW1 circuit | 99.68% | 99.71% | **93.96%** |
| DW1 GRU | 99.50% | 99.41% | 87.85% |

The pulse circuit used the most recent name incorrectly in 1,207
of 2,601 earlier-name questions. It answered only 206 correctly.
Even with just one to four intervening messages it got 88/873.
The structured DW1 memory is a stronger choice for multiple names
on the same lessons, though its size and design also differ.

I underestimated exposure. An earlier name was needed on 8.57–8.80%
of all known-name questions in practice, above the predicted 8%.
This was about 0.30–0.32% of message turns. Each seed included
over 22,000 such questions counting repetitions. The shortage of
examples alone cannot explain the gap between the two designs.
The numbers come from recreating the 54,000 sampled
batches over the three seeds and matching the original fingerprints.

X missed. PW1 C passed S L D K, and I had wrongly predicted K
would miss. F G P passed none. Both DW1 models passed S L E as
predicted. The evaluation uses the existing utterances, generated
labels and held longer examples. There were no new labels for the
networks, changes to inference or use of outside state. Reading
the reference replies to count roles was an offline analysis.
It does not show whether any particular memory got erased.

## PWE • The other name mattered

[All answers counted](round2/results/PWE/digest.txt) ·
[First examples](round2/results/PWE/digest_examples.txt) ·
[Test design](round2/pass_marks_PWE.txt)

It could remember the changed dog and picture together, yet
often gave a wrong name for the cat. In the first ordinary
example it said Noah for the dog and drew the right square,
but called the cat Leo. The owner in that story had said Dora.

Here are PW1 results with the last correction one greeting away.
All 2,304 histories are counted, four independent queries per
history. No cherry-picking cases where the cat was already right.

| What was correct | Circuit | Fixed wires | GRU | GRU with wires |
|---|---:|---:|---:|---:|
| Dog | 2,216 | 59 | 51 | 69 |
| Cat | 72 | 53 | 49 | 56 |
| Describe picture | 2,304 | 133 | 349 | 0 |
| Draw picture | 2,300 | 88 | 361 | 8 |
| All four | 69 | 0 | 0 | 0 |

* Swap just the connections between conversations where both the
  dog and picture differed. The other dog's name came out 2,221
  times. The other picture came out 2,300 times. Swapping just
  node values gave zero for both against the other conversation.
  Still only 64 complete transfers including the unchanged cat.
* [Combine the changes by hand](round2/PULSE_WORLD.md) using three
  states, with no access to the fourth. The dog was right 2,218
  times and the drawing 2,300. Adding without subtraction gave
  557 and 256. These intervention counts are interesting. They
  missed the registered requirement of a successful whole visit.
* With 19 unrelated turns at the end the ordinary circuit got only
  19 complete visits. With unfamiliar drawings close to the questions
  it got 46. No family passed any decision. I predicted T and M on
  the first panel for C. Both wrong.

Same three seeds of each PW1 design, same practice. All visits go
past the training length. All individual names came from the fixed
vocabulary. We set the order and timing and checked responses with an
independent grammar. Copies and arithmetic interventions belong only
to the test. No new training, extra supervision or permanent store.

## PW1 • One pulse and three blank steps carried a conversation

[Scores and all forecasts](round2/results/PW1/digest.txt) ·
[Open the preview locally](round2/PULSE_WORLD.md) ·
[Viewer checks](round2/results/PWa/digest.txt)

The circuit heard one line as one pulse. It let that pulse travel
for three more steps before answering. Only 80 voltages and 6,400
temporary connections survived between messages. It could remember
a name across a picture description and a cup game. The other three designs often said
a plausible name, just the wrong one. In the fixed example all three
circuits said Rex. None of the other nine runs did.

Here is what happened over both pairs of readers, pooling counts
only to explain them. A told answer requires the entire line.
A visit requires **every** answer and drawing, excluding truncated
visits. Results on longer conversations than practice are separate.

| Correct | Circuit | Fixed links | GRU | GRU with links |
|---|---:|---:|---:|---:|
| Told answers | 87.95% | 12.38% | 16.34% | 10.77% |
| Told after 11 or more turns | 60.80% | 6.50% | 9.96% | 6.50% |
| Corrected pictures from memory | 92.43% | 2.72% | 11.87% | 0.81% |
| Immediate requested pictures | 94.63% | 93.33% | 93.99% | 95.02% |
| Whole short visits | 70.99% | 7.25% | 8.85% | 6.54% |
| Told answers on long visits | 72.09% | 11.19% | 13.03% | 9.61% |
| Whole long visits | 8.75% | 0% | 0% | 0% |

**Did the connections actually matter?** With the circuit running
normally it got 47,505 of 54,012 told answers right. Clear the link
histories before each new message, leave the nodes and say the
same things. It got **zero**. Clear just the nodes and it still
got 36,437. Removing links from the GRU with the same 6,480 state
values changed its very low result from 10.77% to 10.80%. Cutting
something can disrupt a model. The independent fixed-link training
supports a role for changing connections too.

**Did time help?** Reading after one tick got 12,799 right (23.70%).
Waiting the three extra ticks raised that to 87.95%. Leave the pulse
on at full strength for all four and get 42.91%. Hold a quarter
strength and get 64.31%. Reducing the peak did not preserve the
score as well as in the small colour game. The altered replies did
not affect later states. The model was trained for one specific delay.

**Where it failed.** Just 507 of 5,796 long visits were right
throughout. Counting in them fell to 49.86%. Of 753 unfamiliar
pictures asked from memory in the short tests, 386 were right.
The 92.43% average on corrected pictures hides 473/530 (89.25%)
on C1's second set, four short of the minimum. Keep the failed mark.
[DW1](round2/results/DW1/digest.txt), with more designed memory,
remains stronger on long visits at 67.03% whole.

C passed V0 B1 B2 B3 B4 B5 B8 S M D. I wrongly expected it to
miss B4 and S and pass B6. F G P passed just V0 B5 B8. I wrongly
predicted B3 for each, and B1 B2 B6 D for P. My prediction of
little effect when clearing P's histories held. No family passes
the full B7 group or H advantage rule.

**Credit.** From scratch, three seeds per design, 18,000 batches,
same practice and replies as DW1, final weights only. We chose the
world, word and pen vocabulary, sentence boundaries, pulse rule,
three silent steps, within-line encoder, output clock, and measure
of success. No supplied roles, timing of corrections, stored list of
facts, independent answering controller or auxiliary target. C and F
isolate wire history. The two GRUs also change the local word and
pen cells. All use about 710,000 learned numbers. Resuming restores
the same live state, including mistakes. It does not establish
overnight learning. PWa reproduced the states and replies of all
12 trained models while showing them. All PWa predictions held.
The window shows a toy conversation and a grid, with no live screen.

## J2 • Could it click, wait and leave a button alone?

[Full counts and earlier skills](round2/results/J2/digest.txt)
· [Parent](round2/checks/J2b/digest.txt)
· [Second sample](round2/checks/JN/digest.txt)
· [How it worked](round2/PRESSURE.md)

The screen and starting hand appeared once with a request to point
and once with a request to click. Only the instruction changed. A hit required
a single clean press and release, then ten ticks on target. Pointing
required **no contact anywhere**. All figures below count successes
out of 576, across three runs. Both models had zero successful clicks
before this practice. Positions were held out.

| Test | C click | G click | C point | G point |
|---|---:|---:|---:|---:|
| Familiar wording | 556 | 575 | 570 | 575 |
| Different wording | 379 | 432 | 456 | 426 |
| Long wait | 559 | 109 | 574 | 351 |
| Hand displaced | 544 | 555 | 572 | 555 |
| Unfamiliar buttons | 548 | 570 | 572 | 574 |

* Zero contacts when asked only to point in familiar words. **25 and
  51 contacts** with different words. On the application controls,
  each selected the wrong button three times. The application could
  accept a press that failed the stricter timing and motion test.
* C did much better after a wait but started moving early in 9 of
  384 cases in one run. Seven was the limit. With a permanently empty
  screen it moved 24 times in 1,152. G stayed still all 1,152.
* Exchange only the new internal signals after the message. No pair
  still passed against the original instructions. Against their donors
  542 and 570 pairs passed. Without the added hand's view of displacement
  neither made a correct delayed click. This is evidence for the role
  of those signals in this particular task.
* Earlier speech and familiar all-eight results held. Motion skills
  deteriorated. One C lost 37.76 points on routes. One G fell from
  128 complete mixed visits to one. Both missed retention.

**I got six forecasts wrong.** C missed D and passed B. G missed D
and X, passed B and Q. Actual passes were F X B A for C and F B Q A
for G. On a [second sample](round2/checks/JN/digest.txt) C missed X
as well. In a new prohibition test it never pressed when told not to
but moved 93 times. The GRUs pressed 14 times. Neither was reliable.

Each added a pressure projection, learned selections over the message,
sustained internal drives and motor cells to Z1R. The old areas were
fixed. Same 6,300 lessons of 96 demonstrations. Pen pose, motion onset,
speed and pressure were targets. Training emphasized the endpoint and
penalized large changes to the old motor output. No label of intent,
parser, click timer or independent controller. All inherited help is
in [the design](round2/DESIGN.md). Synthetic pixels and a private
application only. No operating-system input.

## CAQ • Did a little disturbance take over?

[Full result](round2/results/CAQ/digest.txt) · [Prediction](round2/pass_marks_CAQ.txt)

It usually faded. The circuit was waiting for the second half of a
question. I slipped one unrelated pulse into the first of twelve
empty steps. At one percent of normal strength it changed **none**
of 6,912 individual answers. At ten percent it changed **five**.
Here are whole triples correct out of 2,304, including initial errors.

| Added once | Circuit | Fixed wires | GRU |
|---|---:|---:|---:|
| Nothing | 2,255 | 140 | 319 |
| 0.0001% | 2,255 | 140 | 319 |
| 1% | 2,255 | 136 | 312 |
| 10% | 2,252 | 136 | 317 |

At 0.0001% the median voltage difference fell to 11.0%, 10.2%
and 12.8% of its initial size by the end of the wait. In one trial
it grew at least tenfold. A rare disturbance can still get through.
The circuit passed usefulness and resistance in each run. The
other two passed neither. No family achieved the growth or changed
reply marks. All predictions held. The clean double-precision
answers agreed exactly with the originals in every model.

These are the existing three CA1R runs per design on unpractised
identifiers, the same fixed code, timing, voltage rule and equipment
as [before](round2/CASCADE.md). Only the final colour was a target.
The state is internal. Researchers chose one random sign pattern
per triple, shared across models. Measurements and extra copies
cannot affect inference. Nothing here rules out a particularly bad
noise direction, establishes mathematical chaos or tests long-term
hardware stability.

## One correction can change both a reply and a movement

In [Z1R](round2/results/Z1R/digest.txt) one model hears a change to
a pet's name, has to use that name in a made-up chain, say the
resulting colour and point to it. I gave the memory of the spelling
a path into the earlier word associations. I changed the starting
preference of that path and added ordinary practice answering direct
questions about names. The model never got the intermediate name as
a hint during the chain. The path, fixed twelve internal readings,
earlier teaching signals and movement demonstrations are human designs.

[Unseen names](round2/results/Z1R/fresh.txt), 1,152 requests per row.
Both speech and movement must be right. The three numbers are
independent training runs, each out of 384.

| What changed | Circuit | GRU |
|---|---:|---:|
| Two links, ordinary language | 355 + 335 + 346 | 4 + 368 + 382 |
| Six links after practising two | 181 + 336 + 195 | 8 + 359 + 381 |
| Two links, different language | 345 + 157 + 119 | 3 + 111 + 78 |
| Tell the name before the chain | 348 + 358 + 320 | 8 + 356 + 384 |
| Two ways to change the answer | 185 + 360 + 184 | 5 + 343 + 384 |
| Include two pets | 362 + 347 + 330 | 5 + 359 + 382 |

**On the first row both families said all 1,152 colours correctly.**
The circuit did both jobs 1,036 times and the GRU 754. The circuit
needed at least 346 correct reaches in each run. Its middle run got
335. On the original group it did both jobs 1,041 times, up from
384 before the revision. Silencing the connection on the new set
dropped 1,036 to 25. Training without that connection gave just 3,
despite getting the direct questions about the name right 1,152 times.
The original held phrasing was harder for C than the second set.
Just 153 out of 1,152 on the original versus 621 on the second.
These large swings matter to the person trying to give an instruction.

On [the GRU comparison](round2/results/ZX/second.txt), the hand
could fail even when its internal colour matched the reference
closely. I expected both designs to pass the regular, reversed and
second-pet tests. Both missed all three. They both passed the direct
name and quiet tests. Some earlier skills slipped too. In one circuit
run, following a previously taught kind of word link lost 10.94
percentage points. Passing here would still describe a small language
and an artificial display.

## The first direction helped one model and ruined others

[DW1R](round2/results/DW1R/digest.txt) taught the same six models
again from their identical starting values. I built in a rule for
both designs that lets the first pen movement set the direction of
the rest. It made some unusual shapes much easier in one run. The
revision failed overall.

| Exact performance over two reader sets | Original C | Revised C | Original GRU | Revised GRU |
|---|---:|---:|---:|---:|
| Earlier statements, short | 99.27% | 99.26% | 92.36% | 90.46% |
| Earlier statements, long | 96.86% | 96.65% | 82.29% | 79.36% |
| Decline unknowns, short | 99.87% | 99.84% | 99.66% | 99.69% |
| First session recall, short | 99.83% | 99.74% | 93.93% | 94.44% |
| Draw from a description, short | 95.17% | 37.82% | 96.01% | 15.89% |
| Draw after a correction, short | 92.56% | 36.79% | 94.50% | 20.92% |
| Draw an unfamiliar combination from memory, short | 47.54% | 34.13% | 60.42% | 15.01% |
| Entire short conversation | 93.54% | 63.32% | 80.73% | 41.18% |
| Entire long conversation | 67.03% | 31.37% | 25.88% | 2.71% |

The [fresh confirmation](round2/results/DW1R/new.txt) told the same
story. Original C got **93.92%** of short and **68.02%** of long
visits perfect, revised C 63.68% and 31.36%. On short requests
for new combinations from memory, C2 got 111/111. C1 and C3 got
zero. A simple first step can decide the fate of a whole picture.

[Count just the first move](round2/results/DPY/digest.txt). C1 got
zero of 1,684 new immediate requests entirely right. In **1,350**
the only wrong symbol was that first one. In the same conditions
C3 made 205 perfect drawings and made that specific mistake 786
times. A single rotation could not explain all the failures.
Rotating the first step and rotating all later relative directions
back the other way would leave every later movement unchanged.
That mathematical ambiguity is real. We have no proof that it alone
caused these training differences.

On the [separate memory check](round2/results/DPX/DW1R_digest.txt)
the revised circuit put the desired picture into words 766 times
in 768 and drew it just 249 times. The GRU got 721 and 130. The
revised preview keeps the first seed, as decided in advance.
Use [the original](round2/MIXED_WORLD.md) to see the stronger design.
Neither interprets arbitrary English or uses a real pen.

## Several paths worked together. The strongest alone was a poor guide.

[Use the same 2,304 groups](round2/results/CAS/second.txt). No learning.
The last four steps of each answer are changed. Two versions of a
simple question must both be right. The harder case requires three
answers after twelve quiet ticks between two clues.

| What each cell receives from other cells | Simple | Harder |
|---|---:|---:|
| Everything | 2,303 | 2,255 |
| Only its strongest input | 1,252 | 584 |
| Everything except its strongest | 2,300 | 2,118 |
| Full strength, direction from the strongest | 2,212 | 1,771 |
| Full direction, strength from the strongest | 1,766 | 1,020 |
| Silence only when the strongest disagrees with the total | 2,302 | 2,197 |
| The strongest eight | 2,297 | 1,996 |
| Fixed circuit, everything | 980 | 140 |
| GRU, everything | 1,123 | 319 |

Direction here means the sign of the current after addition. I
expected the strongest signal to be misleading mainly because it
pointed the wrong way. Replacing the **size** of the combined
signal with the size of the strongest one did more harm on every
seed of these two circuit panels. Reinforcement and cancellation
both affect how much gets through. The comparison tells us about
contributions into a node. It cannot identify a complete path across
the network. The cuts are examiner interventions and still need to
calculate every input. [Original training](round2/results/CAS/digest.txt)
gave 2,303 simple pairs too, but only 512 of the harder triples.
The [log](LOG.md) records every missed prediction.

## The connection histories carried the answers even with one word per tick

[Fresh names and wording](round2/results/CW1R/digest.txt). All four
answers have to be right, including declining an unknown person.
Every count is out of 1,152. Each column is a different task.

| Training | Three names | Edit one | Rephrase edit task | Wait 24 ticks | Ask in series |
|---|---:|---:|---:|---:|---:|
| Circuit, original | 934 | 748 | 126 | 532 | 319 |
| Circuit, longer | 1,082 | 980 | 289 | 796 | 465 |
| Circuit, longer with varied practice | 1,041 | 986 | 647 | 943 | 960 |
| Fixed links, same varied practice | 0 | 0 | 0 | 0 | 0 |
| GRU, longer | 376 | 239 | 62 | 39 | 29 |
| GRU, longer with varied practice | 0 | 0 | 0 | 0 | 0 |
| GRU with link memory, longer | 90 | 69 | 13 | 23 | 9 |
| GRU with link memory, longer with varied practice | 1 | 0 | 1 | 0 | 1 |

Changing only the revised circuit's temporary connections to those
from a different story made **3,299 of 3,456** known answers follow
that story. Changing only the charges in the nodes moved 61. The
earlier colour changes survive inside this one model, even with
the words arriving separately. It also learned to say unknown.

I expected enough extra improvement from varied practice to clear
a 15-point margin on both long waits and serial questions on every
seed. It fell short on waiting. Both longer practices passed the
connection test. My forecast missed that for the unchanged lessons.
The new grammar test failed for everyone. The poor GRU result with
the varied lessons makes it important to include the better runs
with the original lessons too. No advantage over every possible
GRU training method follows.

An experimenter picked the vocabulary, fixed arbitrary word codes,
grammar, pulse strength, three quiet ticks and four possible answers.
Only the final answer was taught. No fact slots, supplied roles,
outside memory or feedback of the answers. There is no sentence
generation or drawing in [this test](round2/pass_marks_CW1.txt).

## How long to hold the voltage, and how far the signal travels

On [the revised circuit](round2/results/CAV/second.txt), give the first
half of a question, wait twelve ticks, then give the last half.
Allow four ticks from that final cue through the readout. The same
2,304 held groups are used in each row. Every answer must be right.

| Last signal, one strength per tick | Circuit | Fixed links | GRU |
|---|---:|---:|---:|
| 1, 0, 0, 0 | **2,255** | 140 | 319 |
| 1, 1, 1, 1 | 570 | 26 | 181 |
| ½, ½, ½, ½ | 1,903 | 78 | 221 |
| ¼, ¼, ¼, ¼ | 2,235 | 91 | 151 |

The brief pulse was the only version practised. Four small inputs
with the same total amplitude worked nearly as well. Four full
inputs disrupted the result. These amplitudes are not measurements
of electrical power. With the brief pulse, keeping the strongest
eight exits of each node gave 1,546, eight random exits 380 and
one exit 329. Choosing the strongest eight **at each receiver**
gave 1,996. All these cuts are limited to the last four ticks.
On the uncut run, other incoming signals collectively reversed
the strongest one's sign about a quarter of the time.

[Leave the circuit alone](round2/results/CAT/second.txt) after the
final pulse and read at different times. On the same triples the
score was 422 immediately, 1,481 after one tick, 2,222 after two,
2,255 after three, 1,049 after twelve and 96 after 96. The model
has a useful time to answer. A person chose when to read it.

[Keep the time fixed](round2/results/CAJ/second.txt) and limit how
often the first clue can cross from one node to another. With one
quiet step between clues and two questions per group, one crossing
got 955 right and two got 2,232 against 2,272 unrestricted. With
a conflicting signal in the blocked paths those counts became 10
and 2,238. [Reusing a fixed list of eight](round2/results/CAM/second.txt)
instead of recalculating which inputs mattered reduced the score on
three questions from 2,139 to 1,013. The list depends on the question
and the current state. The index list alone did not reliably tell
the circuit which answer to give.

## The circuit knew what picture you asked for

[Ask in two ways from exactly the same state](round2/results/DPX/DW1_digest.txt).
On eight new combinations in 768 tests the circuit described the
picture correctly **765** times. It drew it correctly **381** times.
The GRU got 753 and 451. The first pen step was right all 768 times
in both. Even among the 387 circuit mistakes, the pen made an
average of just over ten correct steps before going wrong. The same
test on familiar combinations gave 5,376 of 5,376 drawings correct
for the circuit. These are several versions of eight new pictures.
They test recombination inside a small set of words and movements.

In 385 cases the circuit got the words exactly right and the drawing
wrong. Repeating the whole description in the drawing request repaired
103 errors but spoiled 26 successes. A memory that can say what it
holds can still have trouble turning it into a sequence of movements.

## One circuit learned the small conversation and drawing world from scratch

[DW1](round2/results/DW1/digest.txt) has one state for the whole visit.
The same output that spells the dog's name sends the pen right, up,
left and down. Close and reopen the [local sketchbook](round2/MIXED_WORLD.md)
mid-visit and the saved numbers continue. No old transcript, separate
picture model or table of facts. Claude designed this small world.
We gave our two learners whole lines, a lossless vocabulary, a clock
and the end of each user turn. This is easier than learning from a
continuous stream of letters. Both learned from the same final answers.

Two independent reader sets. Each seen by three seeds of each design.
Whole visits require **every** line of speech and pen step to match.

| Test | Circuit | GRU |
|---|---:|---:|
| Whole visits of 6–20 turns | 93.54% | 80.73% |
| Whole visits of 30–48 turns | 67.03% | 25.88% |
| Asked about something told, short / long | 99.27% / 96.86% | 92.36% / 82.29% |
| After at least 11 turns, short / long | 97.38% / 93.47% | 85.74% / 72.53% |
| Told questions in the first short visit of each reader | 99.83% | 93.93% |
| Unknown answers, short / long | 99.87% / 99.12% | 99.66% / 98.01% |
| Draw on request, short / long | 95.17% / 95.00% | 96.01% / 95.66% |
| Draw after a correction, short / long | 92.56% / 94.24% | 94.50% / 94.93% |
| Unseen combinations on request, short / long | 62.77% / 56.84% | 69.24% / 62.98% |
| Unseen combinations from memory, short / long | 47.54% / 48.79% | 60.42% / 58.45% |

All six runs passed the core tests. All thirteen answers in the
example were right, including after a restart. Every one of 959 more
replies per model matched an uninterrupted visit. On the circuit,
clearing only the temporary links before each message took answers
to told questions from **53,618 of 54,012 to zero** in short visits.
Drawings described in the current request barely changed. The
matched GRU received the same kind and amount of link memory.

The eight held combinations of shape, size and direction deserve
their own test. On familiar ones in short visits the circuit got
9,117 of 9,117 immediate pictures and 5,108 of 5,109 recalled ones.
Performance on the new combinations explains why the all-picture
score overstates what the circuit understands. A diagnostic of
the saved numbers is different from learning something permanently.
No real desktop actions or open conversation are tested here.

## The same circuit can learn to wait for a missing piece

Imagine three entries AU, AV and BU, each with its own colour. You
hear A. It might be AU or AV. You hear U later. That could also go
with B. We only count a success if the circuit gets **all three**
questions right. The letters here stand for random patterns never
used in practice. It only learns from the final colour.

Same 80 nodes, starting values, number of updates and fixed-strength
input. [Only the exercises changed](round2/results/CAD/digest.txt).
Longer gaps do cost extra steps. Each entry counts whole groups on
new patterns out of 2,304. The longest gap in practice was six.

| Practice | After 1 step | After 12 | After 24 | Interrupted | Four entries |
|---|---:|---:|---:|---:|---:|
| Original | 1,172 | 537 | 285 | 488 | 198 |
| Wait longer | 1,363 | 910 | 572 | 655 | 237 |
| Make both pieces matter | 2,277 | 1,383 | 728 | 1,644 | 1,328 |
| Both changes | 2,272 | **2,266** | **2,104** | **1,779** | 1,135 |
| Both, fixed links | 450 | 150 | 59 | 70 | 29 |
| Both, GRU | 747 | 331 | 107 | 182 | 146 |

One memory held the **earlier facts**. Another held the **unfinished
question**. On [the original simple pairs](round2/results/CAH/second.txt)
transplanting just the temporary connections between different nodes
changed both answers to the donor's answers 2,278 times out of 2,303.
Moving only node voltages did this zero times. In [a different test](round2/results/CAB/second.txt)
we waited twelve steps after the first clue, then swapped only the
voltages. This time **2,204 of 2,256** went with the donor. Moving
the connections alone did this zero times. Both forms of state
belong to one circuit. These are paired interventions on the trials
it originally got right, with no new lessons.

[How many paths matter?](round2/results/CAR/second.txt) Each node
kept its own signal. On 2,304 simple pairs the full circuit got
2,303, the strongest other input 1,252, the strongest eight 2,297,
and eight random inputs 903. On the harder split questions with a
one-step pause those counts were 2,265, 541, 2,139 and 329. We had
to measure all the signals to do this. This is a test of where the
answer can travel, with no evidence of chaos or of a faster model.

There were costs. On [an older late-choice task](round2/results/CA1R/digest.txt)
success fell from 2,279 to 2,081 pairs, and with two distractions from
2,074 to 1,754. The circuit uses 6,480 working numbers, the fixed
version 80, the GRU 58, at similar learned size. The fourth-entry
test missed its half-right threshold with the combined practice.
[Repeating with slightly different starts](round2/results/CADx/digest.txt)
gave the same pass decisions on the circuit and its fixed version.
All training attempts count.

## ZX • What actually reached the second question?

[We watched the same trials](round2/results/ZX/digest.txt) without
changing a single answer or scored movement. The first two circuits
gave the internal name **less than 0.1% of the mixing weight on
average** on the short requests. The third gave it over 99%.
That third circuit chose the right name to start the lookup
384 times in 384. Its final internal signal did not line up with
the original colour code, even though it spoke and moved correctly.

In the GRUs, the direct question had the right spelling available
in all 1,152 cases, but none of their replies even contained that
name. I underestimated what the GRUs and two of the circuit panels
would hold internally. I overestimated the GRUs' consistency in
choosing a word for movement. Looking for a word, using it and
saying it are three different things. These probes supply candidate
names only to the scorer.

## CAV • Should a thought remain switched on?

[First circuit](round2/results/CAV/digest.txt). Each answer got the
same four steps. On a complete question the 80-node circuit got
2,303 out of 2,304 pairs. When it had to combine two clues given
one quiet step apart, the score was 1,159 of 2,304 groups of three.

| Paths left during the last four steps | Complete | Split |
|---|---:|---:|
| All | 2,303 | 1,159 |
| Eight strongest into each node | 2,280 | 451 |
| Eight strongest out of each node | 2,246 | 205 |
| Eight random exits | 1,008 | 134 |
| Strongest single exit | 771 | 133 |

A small set of strong signals could carry a simple answer. The
weaker ones mattered much more when the second clue had to work
with an older one. In 24% of the simple receiver steps the other
inputs together reversed the sign of the largest single outside
contribution. The node's own input is always separate in this count.
I underestimated how well outgoing selection would do on the simple
task. It was within five points of incoming on every seed.

Keep all paths. Holding the final clue at full strength dropped
the scores to 2,206 and 85. The same total amplitude spread over
four steps gave 2,297 and 1,072. The ordinary GRU went from 1,785
and 168 to 940 and 20 under the full hold. The fixed circuit went
from 1,476 and 264 to 202 and 13. This tests changing the input
after practice on short pulses. It keeps all local mechanisms and
still evaluates every path to select the biggest. The GRU's gates
stay intact. [Details and costs of the comparison](round2/CASCADE.md).

## Z1 • Using one remembered answer to start the next question

A pet gets a new name. Invented words lead from the name to a colour.
On the same screen the model has to **say the colour and stop on it**.
The user never repeats the name in the request.

| All trials with both answers right | Circuit | GRU |
|---|---:|---:|
| Two links, per seed out of 384 | 0, 0, 384 | 4, 318, 332 |
| Six links, per seed out of 384 | 0, 0, 243 | 11, 324, 322 |
| Same facts, ask about the other pet, out of 1,152 | 384 | 664 |
| New wording out of 1,152 | 47 | 178 |

On two links the GRU **said** all 1,152 colours correctly. Its
hand brought that to 654. The circuit said 641 correctly and got
both in 384. Both controls with no new connection scored zero on
the joint task. Same training, three seeds each.

In the third circuit all 384 changed to the alternate target when
we exchanged only the memories used to spell names. Muting their
connection to the second question left 30 right. Yet when asked
for the name alone it gave the exact sentence in just 60 trials.
The GRU did so in none. The extra probe was on a copy. The model
did not get to use its answer.

[Every seed, control and intervention](round2/results/Z1/digest.txt).
Neither connected family passed any of the ten marks across seeds.
I was too optimistic about the shorter and longer chains, reversed
order, crossed changes, choosing the pet and keeping still. New wording,
the full intervention and advantage marks, and [keeping earlier
skills](round2/HISTORY.md) missed as predicted. One circuit lost
27.60 points on a previous six-link test. Same inherited word,
screen and movement design. The one new part mixes the internal
spelling signals with the usual question. No extra label, name
lookup, supplied intermediate answer or outside memory.

## CW1 • Three people's colours, one word at a time

The 80-node circuit could use the name in the question to choose
between three facts. None of these names was in practice. It had
to get **four answers right**, one per person and "unknown" for
a stranger, each asked separately from the same story.

| Whole groups out of 1,152 | Circuit | Fixed links | GRU | GRU with link memory |
|---|---:|---:|---:|---:|
| One fact and a stranger | 1,139 | 0 | 260 | 667 |
| Three facts and a stranger | 976 | 0 | 1 | 14 |
| After one correction | 729 | 0 | 1 | 2 |
| New ways of saying it | 308 | 0 | 0 | 2 |
| Wait 24 steps before asking | 512 | 0 | 1 | 4 |
| Four questions in a row | 298 | 0 | 0 | 5 |

The circuit alone passed the first two. I expected the other
three to handle one fact and the GRU with extra memory to manage
three. Both forecasts were wrong. As predicted all four missed the
remaining tests, including the full comparison rule.

In the correction test it knew the new colour 1,099 times out of
1,152. It kept 1,971 of the other 2,304 right. When I exchanged only
the temporary link values before asking, 2,996 of the 3,456 known
answers followed the other story. Exchanging only node voltages did
that 137 times. That locates useful memory even though it still
makes too many mistakes for the formal intervention mark.

[Every seed and reverse exchange](round2/results/CW1/digest.txt)
· [How it works](round2/WORDS.md). Roughly 15,500 learned numbers
each. The circuit and last GRU carry 6,480 temporary numbers, the
plain GRU 58 and the fixed circuit 80. The test supplies one code
per word, a small grammar, four possible replies and the moment
to read one. It teaches only that answer. No lookup outside the
network. This is a separate experiment with no free speech or hand.

## Was it the introduction or the question?

We [changed just one side](round2/results/VX/digest.txt) of a
conversation about three names. Each visit needs all three complete
sentences. The two models heard exactly the same words.

| Visits right out of 576 | Circuit | GRU |
|---|---:|---:|
| Both familiar | 576 | 576 |
| Just the questions new | 576 | 576 |
| Just the statement new | 268 | 220 |
| Both new | 253 | 223 |
| Different pairings, both new | 257 | 227 |

It matters how the model hears the facts. For the circuit one
new statement pattern worked 96 times in 96, another only 14.
In 233 incorrect individual replies on the fourth row, the right
spelling was still available to the speaking part.

A correction to how I read the earlier results. We demanded “Okay.”
on each individual statement. **Every other reply actually repeated
the right name and role**, in the form “Okay, your dog's name is
Kova.” That was a useful reply. The additional check came after
inspecting the response types and does not change the original grade.

## Does giving it longer to think help?

[The same ordinary circuit, left alone](round2/results/CAT/digest.txt).
Here are the groups where it got every answer right, out of 2,304.
The three-step score remains the one we use.

| Silent steps after the last clue | 0 | 1 | 2 | 3 | 4 | 12 | 96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| One complete question, circuit | 31 | 1,106 | 2,293 | 2,303 | 2,293 | 2,274 | 294 |
| One complete question, GRU | 354 | 912 | 1,586 | 1,785 | 1,299 | 426 | 221 |
| Split question, circuit | 316 | 1,483 | 1,587 | 1,159 | 1,550 | 1,144 | 99 |
| Split question, GRU | 6 | 45 | 123 | 168 | 88 | 1 | 0 |

I did not expect the split question to work better one step early.
Every circuit showed a dip and recovery. Between steps 3 and 12 the
total fell by only 15, but 400 groups came right and 415 went wrong.
Timing is part of the problem. This still uses coded pulses for the
facts, a fixed time for reading and three possible answers.

## Does one pulse actually travel from cell to cell?

[The question reached every cell at once](round2/results/CAJ/digest.txt).
If neighbours could only send what they would have sent in silence, the
circuit got both answers in 32 of 2,304 pairs. Letting the new signal
make one crossing between cells gave 886. Two gave 2,289, close to
the regular 2,303. The GRU also needed multiple crossings. With a
different question as competition the effect was even larger. We
needed extra copies of the network to measure it. The result does
not identify a unique path.

## One sentence, three names (V2)

“My cat is Kova, my teacher is Nela and my dog is Biko.” The
starting model could hear each name separately but could never make
three different new spellings available from that one message.
We let each word change the same memory through its own connections.
The comparison got the same number of weights and updates but had
to use the blended spelling of the whole sentence at each word.

[Complete groups out of 576](round2/results/V2/digest.txt).
A group needs every question answered with the entire correct reply.

| Test | Circuit | GRU |
|---|---:|---:|
| Three in one message with blended spelling | 0 | 0 |
| Three in one message with per-word changes | 576 | 576 |
| Three questions without a reset | 576 | 576 |
| Change two, keep the third | 576 | 576 |
| Four names, more than in practice | 532 | 531 |
| New wording of both statements and questions | 253 | 223 |

After we changed the spelling evidence on those new connections
alone, the circuit followed the changed names 1,502 times in 1,728
answers. The GRU followed them 1,219 times. Only the circuit cleared
that particular threshold across the seeds. Neither earned the
overall advantage.

The separate-message condition is a warning. Both recalled every
name, but the requested “Okay.” to each statement appeared only 582
times for the circuit and 84 times for the GRU in 1,728 opportunities.
Other responses may be acceptable. This is an experiment in the
larger speaking model, separate from the final B1 series.

## Which paths matter depends on what happened earlier (CAM)

Was it always the same eight? I saved which inputs each node used
at each step when answering. Replaying those choices but keeping all
of the circuit's own voltages and connections reproduced every answer.
Then I changed only the selection. [Results](round2/results/CAM/digest.txt)
out of 2,304 pairs on the original simple question.

* The circuit's own choices got both answers right **2,280** times.
* A fixed list of the eight most frequently selected inputs per
  node got 1,611. I counted all other stories and excluded this one.
* Following the selection for an unrelated story got 1,580.
* Using the selection for the **same question with the facts
  reversed** got only 443. Using its own list in reverse order got 2,186.

The identity of useful connections depends on what the circuit
remembered. Yet switching the selection alone made only about 44%
of the initially correct individual answers follow the other story.
The currents still matter. This is the version where we deliberately
limited inputs. The unmodified circuit uses all its connections.

## A handful of strong signals can carry the answer (CAR)

I expected to need more of the circuit than this. When it answered
one simple question, I kept the loop back to each node but let it
hear only a few of the other 79 nodes. I chose the strongest signals
again at every step. [Same test across all three seeds](round2/results/CAR/digest.txt).

| Other inputs per node | Both answers correct out of 2,304 | With total strength restored |
|---|---:|---:|
| All 79 | 2,303 | 2,303 |
| Strongest eight | 2,280 | 2,275 |
| Eight chosen at random | 1,037 | 1,827 |
| Single strongest | 1,068 | 937 |

This supports the owner's idea of several strong paths coming
together. It does not identify a unique sequence of paths. Earlier
we could also remove the largest single input with little harm.
There can be several ways of reaching the same answer. Finding the
top eight still required measuring every input.

**When does a thought need to change the links?** Freeze them after
telling the facts. The simple question still got 2,297 pairs right.
With a pause in a two-part question, complete groups right fell from
1,159 to 232. The harder test was already below the minimum before
that change. The repeated trial with different practice is still to come.

## Memories really crossed between different nodes (CAH)

Many of the strongest signals were loops back to the sending node.
Did each node just remember its own value? [Switch only the histories
on connections between different nodes](round2/results/CAH/digest.txt).
**Both answers switched in 2,291 of 2,303** originally correct pairs.
Switch only the histories of the self loops and the count was zero.

Yet cutting the current that loops back into each node hurt when it
had to combine two parts of a question with a pause in between. All
three answers right fell from 1,159 to 130 of 2,304 groups. Removing
each receiver's strongest other current instead left 1,385. That was
an increase, tiny in one run. A large current can get in the way.
We have evidence for memory between nodes, but cannot trace an
answer to one winning path. Same nine models as below, verified
against every unmodified answer.

## Remembering a choice it made aloud (R1R)

The circuit picked a colour, answered 24 unrelated questions, then
had to say what it picked, recall the user's choice and the dog's
name, and point. [On fresh visits](round2/results/R1R/digest.txt)
it recalled **its own** choice 2,298 times out of 2,304. The GRU
got all 2,304. The whole job worked 2,292 times on the circuit and
1,541 times on the GRU. One GRU could tell us what it chose while
reaching correctly on only 9 of 768. Only the circuit passed the
full long test across all three runs.

We let what it said change the same temporary connections used for
hearing facts. When we secretly switched the signal after that first
reply, the circuit usually described and reached for the other choice.
We also varied practice. The switch shows the model uses the signal.
It does not say how much of the gain came from either change.

New wording still broke both models. On the fresh short test with
different phrases only 931 and 934 visits got all four outcomes.
Neither was reliably still during long conversations. This separate
experiment gives no pass to the combined companion.

## A fact can linger in the connections while a question fades (CA1, CAB)

I tried the owner's electrical pulse idea in a small circuit trained
from scratch. Three invented symbols arrive, each with its own colour.
A later pulse asks for one. All pulses last one step. Each has the
same total strength. A loop can feed back to itself or to any of the
other 79 nodes. The connections change with activity even during a
pause. Only the final answer earns feedback during training.

[Change two colours, then ask the same question twice](round2/results/CA1/digest.txt),
once in each version of the story. The circuit answered **both**
correctly in 2,303 of 2,304 pairs. The same circuit trained with fixed
links got 1,476. A similarly sized GRU got 1,785. Erasing the circuit's
node voltages left the score at 2,303. Erasing its connection histories
left 183. Switching just those histories made both answers follow the
donor in 2,293 of the 2,303 previously correct pairs. The circuit uses
far more changing state than either comparison. [How and why](round2/CASCADE.md).

There is time to think after a clue. The circuit got 334 of 2,304
late choices right in pairs on the final pulse itself and 2,279
three ticks later. But a final clue could sometimes suffice on its
own. [A harder question](round2/results/CAB/digest.txt) requires both
parts. Tell it AU, AV, BU have different colours. Ask all three
separately from that same history. Require three correct answers.

| Quiet ticks between the two halves | Circuit | Fixed links | GRU |
|---|---:|---:|---:|
| 0 | 2,131 | 331 | 218 |
| 1 | 1,159 | 264 | 168 |
| 4 | 903 | 160 | 60 |
| 12 | 512 | 73 | 13 |

All counts are out of 2,304. None passed the short or long test.
When both clues came in quick succession, the first clue usually
travelled in the voltages. The older facts travelled in the links.
There was no clear evidence for a single winning route or for
runaway sensitivity. This is an artificial memory test, separate
from the speaking and drawing model.

## It can say a pet's name and still fail to use it (Z1b)

The revised game players got an unfamiliar request. Remember a
corrected pet's name, use two definitions to find which colour it
stands for, say the colour and point to it. The name itself was
absent from the request. In separate continuations a direct question
about the name produced 816 of 1,152 correct circuit replies and 911
GRU replies. The two-step question produced zero correct spoken
colours on the circuit and one on the GRU. **Neither got speech and
pointing right together in a single case.**

Changing the middle of a longer chain, reordering the facts or asking
about a different pet in the same history also failed. These are the
six untouched Y1R models before any combined practice. The next test
will compare practice by itself with giving the circuit a connection
from the memory it uses for spelling back to the one it uses for
associations. No supplied intermediate name.

[Scores](round2/checks/Z1b/digest.txt) · [Requirements](round2/pass_marks_Z1.txt).
The separate name probe sees the same initial state, but its answer
never enters the model's scored continuation.

## Often it could spell the right name even when the answer was wrong (AX)

I was too quick to blame the final question. On 576 new stories I
varied the introductions, the correction and the questions separately.
Each story was replayed eight ways, always with the same facts.

| Whole four-person groups correct | Circuit | GRU |
|---|---:|---:|
| All wording familiar | 561/576 | 544/576 |
| Only introductions unfamiliar | 177/576 | 401/576 |
| Only the correction unfamiliar | 418/576 | 453/576 |
| Only the questions unfamiliar | 411/576 | 502/576 |
| All wording unfamiliar | 128/576 | 304/576 |

Averaging over the four matched backgrounds per seed, new questions
cost the circuit 12.63 to 17.94 points on individual answers. New
introductions cost 14.42 to 37.14. Neither had the largest effect
consistently. The GRU also had no single dominant cause.

In the all-new condition, one of the circuit's two spelling outputs
had the correct name in 774 of 1,026 wrong answers. The GRU had it
in 250 of 439. On the test for at least half in every seed the circuit
passed, the GRU missed. Having the letters available does not tell
us whether it knew which answer to choose. The gap makes choosing
and saying the name a separate problem from retaining it.

[All combinations](round2/results/AX/digest.txt) · [Test](round2/pass_marks_AX.txt).
Same frozen A1 models and supplied interfaces. The wordings were
previously tested, the examples were freshly generated. Neither passed
the full unfamiliar test. I was wrong about the question dominating
in either family and about available spellings in every GRU run.

## A circuit can learn the short game, but the long one depends on the run (Y1R)

Starting on a colour, the model hears a series of instructions to step,
turn around, or wait. Ask it to say where it ended and point there.
With familiar wording at eight actions the circuit went from **2 to
1,121 correct on both out of 1,152**. A second draw gave 1,126. All
three runs cleared the marks. The GRU got 768 and 762. It spoke almost
perfectly but one run often pointed incorrectly.

The word circuit now lets the instruction change how the previous
state affects the next. This is a product of two learned signals.
I also changed the practice. I cannot credit this whole gain to the
product. Switching off just that connection at test cut the short
circuit result from 1,126 to 89 on the second draw. Both designs got
the same opportunity, feedback, vocabulary and earlier assistance.

| Both words and pointing right, first draw | Circuit by seed /384 | GRU by seed /384 |
|---|---|---|
| 8 actions, familiar wording | 366, 371, 384 | 7, 377, 384 |
| 8 actions, unfamiliar wording | 150, 212, 67 | 16, 329, 239 |
| 64 actions | 37, 38, 383 | 6, 223, 381 |
| 256 actions | 10, 22, 383 | 6, 105, 374 |

The strongest circuit run repeated its long result on a fresh sample,
384/384 at 256 actions. It also moved early in every one of those
histories. No selecting that run as the answer. All three lost
between 7.03 and 13.28 points on their earlier eight-fact conversations.
Neither family preserved the earlier skills or met the quiet requirement.

**Does it understand the moves?** From a short start, try eight
continuations and ask where it is now and after another step. Both
families got all 16 answers in every one of 1,152 starts. With 32
more commands before those choices, the three circuit results were
3, 13 and 384 out of 384. The GRU got 384, 241 and 384. Knowing how
to make each move doesn't guarantee that repeated moves leave the
model in the right place. On the separate five-way check after 48
commands, neither model passed on all three seeds.

[Main results and missed forecasts](round2/results/Y1R/digest.txt) ·
[Five continuations](round2/results/YX/second.txt) ·
[Sixteen answers](round2/results/YC/second.txt) ·
[Earlier skills](round2/HISTORY.md). The changes add no external
state or intermediate answer labels. The inherited tasks still use
human-designed inputs, motor goals, timing and supervised practice.
No further revision of this test.

## The letters in the question can now change which memory it reads (A1)

Tell it four people's names and their pets. Correct one pet. Freeze
that moment, then ask about each person in turn from that same state.
Each name is new. The dictionary maps every one to the same unknown
symbol. The old design had no way to use the actual letters of the
question to choose the right spelling memory. Its two sources could
offer at most two different correct names under these conditions.

I connected a learned mixture of letter signals to the existing memory
addresses. There is no extra storage. With the same training and sizes,
a control lets only dictionary information into the new connection.

| All answers right in a group | Circuit | GRU |
|---|---:|---:|
| Control with familiar phrasing, four known people | 0/576 | 0/576 |
| Actual letters, same test | 570/576 | 557/576 |
| Four questions followed by an unknown, continuously | 569/576 | 555/576 |
| Both types of names use the same alphabet | 565/576 | 559/576 |
| Unfamiliar introductions, corrections and questions | 136/576 | 287/576 |
| Eight people instead of four | 415/576 | 338/576 |

Both models got all 576 corrected replies on the ordinary four-person
test. I then changed only the new signal during the question, giving
it the letters of the next person's name. The circuit gave that
person's answer 2,276 of 2,304 times, the GRU 2,268. Neither gave
the original answer even once. This identifies the route they used.

Both passed known names, the continuous exchange, the causal test and
the earlier skill checks. The circuit also passed unknowns and the
shared alphabet on every seed. I missed those two, the preservation of
old skills in both, and refusals by the GRU control. Both missed new
wording and the longer test. In the latter the circuit got all eight
right 153, 130 and 132 times in 192 groups. Two seeds missed the
70% line even though the pooled score exceeds it. Neither family won
the registered comparison.

[Scores](round2/results/A1/digest.txt) · [Predictions](round2/pass_marks_A1.txt)
· [Connection](round2/guest_model.py). This is a separate Q1R experiment.
The spelling mechanism, alphabet, dictionary, word boundaries, memory
update and prior teaching are supplied. The new practice used completed
replies alone. No answer key, stored list of people or memory operation
is supplied at inference. Results do not transfer to the B1 model.

## Three names in one breath broke the listener (V2b)

Imagine telling the companion the names of your cat, teacher and dog.
I gave it three new names for familiar roles, in a different order from
one visit to the next. Then I asked about each of them from the same
moment. The questions never contained the names.

| Starting model | All three right after separate messages | All three right after one message | Individual answers right after one message |
|---|---:|---:|---:|
| Q1R circuit | 546 / 576 | 0 / 576 | 298 / 1,728 |
| Q1R GRU | 545 / 576 | 0 / 576 | 325 / 1,728 |

I expected the failure on the single message and the measured limit
on both models. The difference between the two ways of introducing
the names also includes wording and extra time. A separate check
of the memory itself shows why even perfect understanding of those
three questions could not suffice in this test.

Each time you speak, each of two parts of memory can store a blend
of the letters in your message. Ask about a person later and the
model can turn that blend up or down. It cannot make the third
initial win if it didn't win in either blend. I chose different
initials absent from every question and checked a letter absent
throughout to catch ties and negative signals. On all six models,
each set of three questions had **at most two of the right names**
available to the speaker. This concerns new spellings given all
at once, from rest. The separate-message results show it can hold
more than two facts.

Both models had Q1R's earlier practice, word boundaries, dictionary,
two fast spelling memories, learned keys, hand, earlier control labels
and timing. No new lessons, labels or outside memory. Invented names
withheld. [Results and checks](round2/results/V2b/digest.txt) ·
[Reason for the limit](round2/pass_marks_V2.txt)

## It knew the first step. Repeating the rule was hard. (YC)

We started each player facing one of two ways at one of three spots.
From that moment we tried eight short continuations. Each time we
asked where the player was and, in a separate copy of the same
situation, where one more step took it. The second answer exposes a
wrong direction even when the first colour is right.

On Y1 the circuit gave the right colour now and one step later at
all **1,152** familiar starts. After one further turn it still got
the current colour every time, but the next colour only 825 times.
With “turn, then step” split across two requests it got both answers
only 461 times. The GRU kept both answers right throughout the
short familiar exercise.

| Starting situations with all 16 answers right /1,152 | Circuit | GRU |
|---|---:|---:|
| Short, familiar | 335 | 1,152 |
| Change the words of the actions | 122 | 935 |
| First play 32 more moves | 0 | 770 |

The short games can be familiar. The second and third rows test
transfer. Only the GRU passed the short test across all seeds.
All six forecasts were right. These were the same Y1 agents in
the simulator, with time to move after every message and no added
supervision. This locates a behavioural failure. It cannot tell us
how the cells represent the game.
[Every transition on every seed](round2/results/YC/digest.txt)

## It remembered a choice it made itself (R1)

The model picked a colour. Later it heard the user's choice and a
correction, answered a question about a new dog, recalled both
choices and pointed to its own. In two otherwise identical visits,
only its random draw during the **first reply** changed. A new
connection let the outgoing words affect the ordinary memory voltage.
Both versions trained on the same conversations and movements. The
control took the user's words at that connection instead.

| Out of 2,304 visits in each row | Circuit | GRU |
|---|---:|---:|
| Recalled own colour, familiar wording | 2,304 | 2,304 |
| All three answers and a held reach | 2,192 | 1,543 |
| All four with new wording | 554 | 387 |
| Recalled own colour after 24 interruptions | 1,118 | 2,304 |
| All four after 24 interruptions | 977 | 1,506 |
| All four in familiar controls without own words | 0 | 0 |

On 1,526 familiar visits the circuit had made a different choice
from its matched partner. When I exchanged **just the signal from
the first reply**, it said and reached its partner's colour 1,448
times and its original colour zero times. It still got the user's
colour right 1,524 times and the dog's name all 1,526 times. Silencing
that signal once cut joint success to 460. Neither control ever got
both self-reports right when the two first choices differed.

The circuit passed the short test and the swap test. One GRU reached
only 7 of 768 familiar choices despite saying them all correctly.
The other two reached every one. Two circuits made unwanted contacts
during pointing. The GRU had none on these familiar requests. Only
the GRU family passed the quiet test. Neither family passed new
wording or long interruptions on every seed. Both kept their earlier
familiar conversation scores within the limit, including the controls.
I got that last forecast wrong throughout, and missed the circuit
contact failures and the GRU failures on the short and swap tests.

This was a separate copy of Q1R with a designed reply boundary,
a new path into the same cells and demonstrated words in practice.
At test the agent sampled its own words freely. The scorer checked
what it said. No diary, external answer or access to the random draw
at the next turn. This finding is specific to a taught three-colour
choice. It is not part of the final candidate.
[All counts and interventions](round2/results/R1/digest.txt) ·
[What was predicted](round2/pass_marks_R1.txt)

## It said “Okay” to every move and lost its place (Y1, YX)

Start on red, move one step, turn around, move again. Should you
end up back on red? This is deliberately a tiny world. There are
only three places and two ways of facing. The model had to infer
how the game works from conversation and demonstrations. No visible
board during the game. New sequences even in familiar language.

| Whole answers, then both speech and pointing right out of 1,152 | Circuit | GRU |
|---|---:|---:|
| Eight moves | 390 / 2 | 1,141 / 706 |
| Eight, new wording | 335 / 1 | 737 / 420 |
| 64 moves | 397 / 0 | 811 / 422 |
| 256 moves | 391 / 0 | 569 / 330 |

The circuit got **every one of the 10,368 short acknowledgements**
on the first row. Its next answer was about as accurate as a guess.
It still pointed to every familiar colour when named directly.
The GRU learned much more of the game, but only one seed passed the
short and 64-move tests. Neither family passed the quiet or retention
checks on all three seeds.

A second check put two players on the same colour facing opposite
ways, after 32 identical moves at the end. We asked what happens
next five ways from that same moment. **Zero of 1,152** circuit
histories gave all five answers right. Only two gave answers that
even fit together. GRU scores were 296, 42 and 364 of 384. I was
wrong about the circuit learning the game, and too optimistic
about short joint performance and stillness in both families.
This is a real limit on what the earlier memory results tell us.
[Acknowledgements, actions and older skills](round2/results/Y1/digest.txt) ·
[Five continuations and state exchanges](round2/results/YX/digest.txt)

## The hand drew the other stroke too large (OY)

The previous result sounded like forgetting. In this test the hand
actually made the other stroke. It was **too big in all 606 familiar
cases recovered by the gradual update** for the circuit. Each was over
10% larger than in the successful replay. Typical differences on the
two affected seeds were 46% and 20%. The corrected strokes changed
only about 1.5% in size. We measured the spread of contact points
around their own centre. That alone cannot tell us if the outlines
were identical.

| Complete plans on fresh histories /320 per seed | Circuit | GRU |
|---|---:|---:|
| Live | 320 / 32 / 2 | 0 / 52 / 107 |
| Gradual on all three statements | 320 / 320 / 320 | 101 / 320 / 320 |
| Only write strength on the two original statements | 320 / 320 / 320 | 105 / 320 / 320 |
| Only write strength on the correction | 320 / 32 / 2 | 0 / 52 / 108 |
| Only the older editor's contribution | 320 / 32 / 2 | 0 / 52 / 124 |

One circuit had learned to use around 65% strength to write the
first two shapes and 98% for the correction. At run time it wrote
all three at full strength. Restoring the **strength of the first
two writes alone** recovered every one of those 606 drawings.
That is why I'd check that practice and live use have exactly the
same continuous arithmetic before adding another memory.

Both architectures passed the write-strength and size tests.
My only misses were expecting both opening-only interventions to pass
on G. Although G1 got 105 right with opening writes alone, only 88
of the 101 recovered by the full intervention were among them.
These replays used the known timing of the three statements and
unchanged O1R weights. They did not improve the official live scores
or establish the same explanation for unfamiliar wording.
[Counts including held wording](round2/results/OY/digest.txt) ·
[Protocol](round2/pass_marks_OY.txt)

## It drew the correction. It lost the other shape. (OX)

I predicted the opposite. On fresh histories in familiar language
the live circuit drew the corrected member of the pair **960 out of
960 times**. When the other member also had to be right, only 356
whole pictures survived. A second, independent stroke count agreed.

| On the same histories, whole drawings /320 per seed | Circuit | GRU |
|---|---:|---:|
| O1 before the revision | 320 / 320 / 320 | 110 / 320 / 320 |
| O1R live | 320 / 32 / 4 | 0 / 52 / 121 |
| O1R with gradual updates for three statements | 320 / 320 / 320 | 115 / 320 / 320 |
| O1R live, withheld wording | 239 / 11 / 22 | 0 / 35 / 88 |
| Gradual updates, withheld wording | 202 / 61 / 66 | 47 / 171 / 234 |

During practice the strength of one signal matters. In live use the
sign of that signal decides between two ways of changing the drawing
memory. In familiar wording **all six picked the new one on every
statement**. Forcing that choice, or copying the old yes/no decisions,
changed nothing. Restoring the gradual calculation on just the three
statements recovered every missing drawing for C. On unfamiliar
wording it even hurt the first circuit. Keeping the memory blank
gave zero complete pictures in every comparison.

This is a diagnosis. The observer knew when those three messages
occurred. It supplied no shapes, roles, addresses, hand commands or
correct speech. The gradual calculation changes both the mix with
the older page and the strength of the new writing. It need not be
a better live rule on other tasks. No weights or release grades
changed.

I expected the gradual calculation to pass on familiar wording for
both and miss the gain test on withheld wording for both. The GRU
did the reverse. I was wrong about forcing the choice on all three
statements and about copying the earlier decisions for C. Every
weak seed in both families did worse on the unchanged shape, against
my forecast. Other forecasts held.
[Counts and controls](round2/results/OX/digest.txt) ·
[Predictions](round2/pass_marks_OX.txt)

## It got the old skills back, but often lost the corrected drawing (O1R)

Before either spatial lesson the circuit got all six parts right in
360 of 384 visits. That fell to 22 after O1. It is **back to 360**.
The GRU went from 244 to 5 and back to 244. Both passed every limit
on losses to older skills. This counts successes at each stage. We
didn't check that they were the same individual visits.

| Complete drawings on the second set, seeds 1 / 2 / 3 | Circuit | GRU |
|---|---:|---:|
| One named shape on blank paper /640 | 640 / 576 / 592 | 640 / 640 / 640 |
| Two named together, familiar words /320 | 320 / 320 / 320 | 320 / 320 / 320 |
| Two from a corrected plan /320 | 320 / 32 / 4 | 0 / 54 / 116 |
| Same test after 24 questions /320 | 320 / 32 / 4 | 0 / 48 / 120 |
| Two named together, new wording /320 | 243 / 258 / 263 | 234 / 236 / 238 |
| Corrected plan, new wording /320 | 244 / 16 / 47 | 0 / 40 / 98 |

On both sets, both designs passed the single-shape and direct
two-shape tests. Changing just the shape name left **zero** correct
against the original target on all six models. This is actual contact
on blank paper. Their ten shapes, timing, two drawing intervals,
screen, examples and motion teaching are designed. They do not
invent a new picture or use the operating system.

The weak spot moved. In O1 the circuit got **960/960** corrected
plans right on the first set. Now it gets **358/960**. On the second
set the first seed still follows an exchanged drawing memory 320/320
times. The other two do it only 32 and 4 times. The ordinary wording
of the request matters too. Sometimes a comment about shapes starts
ink. That is a reason to keep this in a simulated window.

We changed practice and how much the learner paid for taking over
other tasks. We also softened competing addresses once when resuming.
The same model and state ran both sets. We can't assign the recovery
to any one change. I expected both to keep the correction, use it
after interruptions, follow the switch and stay quiet. Both missed
all four tests. I was too pessimistic about keeping old skills.
I got the single, direct, rewording and visit-count forecasts right.
[Scores and controls](round2/results/O1R/digest.txt) ·
[What changed](round2/pass_marks_O1R.txt).

## It can draw a correction from memory, with a steep cost elsewhere (O1)

The first circuit was told “My first shape will be the triangle.”
The user picked a line for the second one. In one history they changed
the first to a diamond. In another they changed it to an arc. Both
ended with “Draw them with the first to the left of the second.”
It drew the right pair both times. Exchanging just the drawing memory
between the histories exchanged the pictures.

| Whole drawings, seeds 1 / 2 / 3 | Circuit | GRU |
|---|---:|---:|
| One shape, unfamiliar words /640 | 166 / 289 / 8 | 504 / 433 / 560 |
| Two shapes, new combinations /320 | 320 / 320 / 320 | 320 / 320 / 320 |
| Two from a corrected plan /320 | 320 / 320 / 320 | 122 / 320 / 320 |
| After 24 questions /320 | 320 / 320 / 320 | 101 / 320 / 320 |
| Corrected plan, new wording /320 | 226 / 227 / 304 | 71 / 262 / 293 |

The circuit drew **all 960** corrected plans in familiar language
and all 960 again after the interruptions. After swapping the page
each followed the other person's request. None met its original goal,
and none succeeded with the page erased. No earlier ink. These are
actual contacts on simulated paper. Relative positions can vary.
We supplied ten styles of mark, demonstrated paths, contact times,
drawing requests and replies. The model learned how to use its single
page. No intermediate write, read, role or address was labelled.

I expected both designs to pass the single-shape test. Both failed.
Practice used “a” or “an” there. The exam used “the”. A single new
wording change can also change its interpretation of the task. I
underestimated the circuit on corrected plans, delay and memory
exchange and the GRU on staying quiet. Both failed the joint retention
requirement as expected.

**The earlier six-part visits collapsed.** The circuit went from
108 / 128 / 124 complete visits per 128 to 0 / 21 / 1. The GRU went
from 0 / 127 / 117 to 0 / 1 / 4. All six also lost familiar
conversation and conditional drawings. Every old parameter was
unchanged. The new connections can still take control of the page,
hand and speech on an old request. That makes it especially important
to check the older skills every time.
[All counts](round2/results/O1/digest.txt) · [Rules](round2/pass_marks_O1.txt) ·
[First pair](round2/results/O1/C1_first.json)

## Four questions, only two possible new names (A1b)

This is a limit of the present circuit and the GRU that shares its
memory design. Here is the first test. Four people each have a pet.
One pet gets a new name. Ask about each person separately from the
same conversation. In the first circuit both spelling choices on
**every question** were Topoutus, the discarded name. It even said
“Your teacher's name is Topoutus.” No teacher had been mentioned.

Why more practice alone cannot solve this particular test

- Both the people and the pets have new names. The names of people
  use one set of letters and the pets use another. All the people
  look like the same unknown word to the part that chooses a memory
  address.
- The literal letters are available, including to other parts of the
  model. But changing the person in the question can only change
  scores for letters in that person's alphabet in the two spelling
  choices. The pet letters compete in exactly the same order.
- So at most two of the four different correct names can be available
  from these two choices. The other words the model can say are in
  a fixed dictionary which contains none of them. This places a 50%
  ceiling on this test even with perfect selection. It does **not**
  put a two-fact limit on memory in general.

On 192 groups per seed and family, we measured every required
difference as exactly zero and never saw a third pet name available.
Before any practice on this task, each family gave zero exact
sentences out of 2,304 requests. Even allowing other wording, the
first pet name mentioned was right only 236 times for the circuit
and 377 for the GRU. A correct name was available 420 and 517 times.
Neither reliably declined to guess about a fifth person. The names
and sentences are made up. The test isolates a specific failure in
choosing an answer, not the quality of normal English.
[Proof and predictions](round2/pass_marks_A1.txt) ·
[Counts](round2/results/A1b/digest.txt) ·
[First group](round2/results/A1b/A1b_C1_guest_examples.json)

## A link can be useful even when it carries a zero (HZ)

Imagine learning that two words go together. The model can choose
to store both in the **address** of the memory. Even storing zero at
that address changes how the two individual words read back. For
example, if a mixture of two signals has to give zero, their separate
answers have to offset one another. That can connect several clues.

I tested this on new six-link puzzles. Each number is out of 384
and requires both saying the whole answer and moving to the right
place. The last three columns give the model just one internal read.

| Model | Usual 12 reads | One read | One, intermediate values set to zero | One, those writes removed |
|---|---:|---:|---:|---:|
| C1 | 173 | 282 | 246 | 0 |
| C2 | 384 | 0 | 3 | 0 |
| C3 | 168 | 24 | 236 | 0 |
| G1 | 7 | 0 | 0 | 0 |
| G2 | 371 | 0 | 0 | 0 |
| G3 | 384 | 5 | 6 | 0 |

Two circuits showed the predicted alternating sign as the chain
grew, through six clues. In C1 the blank writes still did useful
work. Yet it lost 36 answers and missed the required 65% joint
score. I was wrong to predict it would pass both that test and the
one that depended on it. C3 actually improved when I removed the
values. The most successful circuit, C2, used repeated reading very
effectively and failed completely with just one read. Two of the
GRUs followed a similar pattern.

All six passed the exact replay check. Neither family passed any
of the other marks across all seeds. The experimental changes require
knowing which clues name colours. They never enter normal operation.
This is evidence of different solutions to the same training problem.
It does not establish a unique advantage for charge cells.
[All depths and controls](round2/results/HZ/digest.txt) · [Rules](round2/pass_marks_HZ.txt)

## The wording of an earlier sentence can spoil a later answer (QX)

What went wrong when we changed the way people spoke? I replayed the
same visits, changing just the latest question or just the earlier
conversation. For each of the five turns that needed memory, I checked
the entire reply. On two samples and three seeds the circuit missed
2,981 of 15,360 such replies. The matched GRU missed 3,422.
Both got all 15,360 with familiar phrasing throughout.

| What was enough to fix a missed reply | Circuit | GRU |
|---|---:|---:|
| Only changing the latest question worked | 932 | 635 |
| Only changing the earlier turns worked | 1,087 | 2,142 |
| Either change worked by itself | 861 | 419 |
| It took both changes | 101 | 226 |

On the turn asking who had actually been there, changing only the
earlier wording fixed **all 428 circuit misses and all 538 GRU misses**.
Some visits share names. These are counts of replies, with no new
human speakers in the test.

A separate experiment kept the difficult question intact. I replaced
just two parts of the model's memory with its own record of the same
visit in familiar words. This repaired 1,622 circuit replies and spoiled
101 correct ones. The GRU repaired 2,052 and spoiled 99. Putting in
the record of a different group fixed zero in either family and
spoiled every correct reply on these turns. The replacement uses a
second trial with known matching facts and is for diagnosis only.

I expected the immediate wording to matter much more on the later
turns overall. It didn't. I also underestimated what was carried
by those two matrices. Better handling of what people **tell** the
circuit is at least as important here as recognising their questions.
[All results](round2/results/QX/digest.txt) · [Rules](round2/pass_marks_QX.txt)

## It can carry the conversation through a change of order (Q1R)

In the first new example the user opened with “Hey, I'd like some
company.” C1 replied “Okay, your favourite colour is company.”
It went on to give the next eleven replies exactly. It greeted both
Tagurika and Rusuka by name, brought Fenezi into the story and later
remembered which pet had actually been there.

**All six models answered every familiar conversation correctly**,
even when choosing an activity came before naming the pets and the
two invitations came in reverse order. I expected that combination
to break the conversation. It had never occurred in practice.
I underestimated how well both designs could carry state.

Changing the words exposed a different limitation. Every number below
requires twelve complete replies in one visit, with new names. For
the last row only the final four have to be correct after the 24
interruptions. Each cell is out of 512.

| Conversation | C1 | C2 | C3 | G1 | G2 | G3 |
|---|---:|---:|---:|---:|---:|---:|
| Familiar, original order | 512 | 512 | 512 | 512 | 512 | 512 |
| Familiar, new order | 512 | 512 | 512 | 512 | 512 | 512 |
| First set of held wordings | 159 | 135 | 178 | 200 | 123 | 163 |
| Second set of held wordings | 97 | 88 | 65 | 76 | 114 | 86 |
| After interruptions, second sample | 501 | 495 | 509 | 512 | 512 | 512 |

The last two samples used prompts I wrote after freezing the lessons.
They are not independent human conversations. On the second held set,
the circuit went from **8,760 to 15,584 exact replies in 18,432**.
The GRU went from 10,642 to 14,996. This comparison keeps the continuous
signal from QA in both versions. Whole exchanges rose from 0 to 250 of
1,536 for C, from 4 to 276 for G. No model reached the required 80%.
An exact reference is strict about wording. Calling company a colour
also shows errors that no reasonable scoring change would fix.

The two-name greeting still followed an exchange of the fast language
matrices in every one of the 1,536 familiar trials in each family.
Clearing them left none right. The three circuits still reached
all 384 named spots each. But the first circuit lost **29 of 192**
complete twelve-stroke pictures. The third lost 4.27 points on paired
M2 and 5.99 on six-link answers with movement. The GRU also lost some
pictures. Neither family retained every earlier skill within the
agreed limits, against either Q1 or H1R.

The other wrong forecasts were both families keeping their earlier
skills relative to Q1, and the GRUs passing the quiet test. Both
passed familiar, interrupted, transfer and the gain in individual
sentences. Only C passed quiet. Both missed the everyday questions
as a group. The Q1R control forecasts before training were right.

**What changed.** More ways of saying the same thing, harder practice
on missed replies, ordinary complete answers, the same vocabulary,
turn boundaries and state. All 10,800 updates on all six models.
Matched within one percent, both for active and total weights. No
labels marking the names, topic, memory operations or choice of pet.
Earlier hand, attention, picture, association, movement, spelling,
timing, simulation and training help as in Q1. No dialogue script or
second speaker at inference. No HC intervention.

[Original tests](round2/results/Q1R/digest.txt) ·
[New tests and changes](round2/results/Q1R/fresh.txt) ·
[First examples](round2/results/Q1R/Q1Rw_C1_social_examples.json) ·
[Incoming scores](round2/checks/Q1Rb/digest.txt) ·
[Protocol](round2/pass_marks_Q1R.txt).

## Separating the address helped one circuit and hurt others (HCR)

My prediction was too optimistic. I tried removing the part of a
memory address that lined up with the signal being stored. This was
a fixed calculation on every write. All weights, names, drawings
and scoring stayed the same. I tested the two changes separately
and together, with the same six H1R models. In a second sample, I
excluded all the made-up names from the first study.

| Three clues, second sample. Correct spoken changes out of 384 | C1 | C2 | C3 | G1 | G2 | G3 |
|---|---:|---:|---:|---:|---:|---:|
| Usual write | 183 | 159 | 186 | 151 | 186 | 179 |
| Keep a connection open | 106 | 384 | 183 | 384 | 383 | 384 |
| Separate address from value | 188 | 167 | 182 | 152 | 190 | 167 |
| Both changes | 114 | 367 | 300 | 368 | 378 | 375 |
| Both changes, one read instead of twelve | 100 | 44 | 119 | 5 | 71 | 109 |

The third circuit gained **117 correct replies** over keeping the
connection open alone. On the original sample the gain was 151.
But the first stayed well below even the ordinary write. C2 and
all three GRUs lost ground compared with just keeping the connection
open. All six missed my six-link standard with the two changes
together. I would leave this change out of the companion.

In the third circuit, the median dot product between the two write
addresses for the changed clue went from 0.539 to 0.977 on the second
sample. In the first it barely changed, 0.502 to 0.501. Dividing by the true lengths of the addresses confirmed these
values. The spoken, motion and intervention counts are independent
of this calculation.

I expected the circuit group to pass three clues, the three-against-one
test, transfer, retention and address alignment. It missed all five
using the stored address statistic. The GRU unexpectedly missed six
links and retention. Other predictions held. The GRU passed the extra
thinking time test on both samples. C2 did too, but the circuit group
did not. The saved state was identical before the one-read and twelve-read
requests. All four comparisons used the same clocks and earlier
assistance as HC. No change was made to the v1 training path.

[Every paired result](round2/results/HCR/digest.txt) ·
[Registered predictions](round2/pass_marks_HCR.txt).

### Which words went into the two signals? (HV)

The two addresses had the lengths I expected. **The value written by
the first circuit sometimes had almost no strength at all.** The
smallest value had length 0.0012, where a full signal has length one.
This matters because the HCR change tried to remove the direction of
that value. Subtracting a near-zero signal would do very little.

Consider a sentence like “Tova means Rini.” I measured the share of
attention that each name received during the statements being reversed.
In the second sample the first circuit used an average 43% Tova and
55% Rini for the address. The other input, for the value, gave Rini
about **0.1%**. For C2, the address gave Tova 97% and the value gave
Rini 97%. C3 mixed the two names in the address but gave Rini about
79% of the value. These weights do not tell us how much of an answer
came from each word. Several signals can contribute to the same result.

On that sample the fraction of statements putting over 80% on both
expected words was 0, 728 and 0 out of 768 for the circuits. For the
GRUs the counts were 768, 660 and 768. Each distinct definition is
counted in both orders. I was wrong to predict all three GRUs would
pass this check. The other predictions held.

Every original response and movement **count** checked out. The
reconstructed directions agreed. Recalculating the actual cosines
did not change any HC or HCR decision. All six earlier weights were
unchanged. The observation used the two ordinary T samples with the
same inputs and assistance as HC. I labelled token roles only for the
offline measurement, after the model had produced its answers.

[Direction lengths and attention](round2/results/HV/digest.txt) ·
[Rules](round2/pass_marks_HV.txt).

## Why changing a word's meaning was hard (HC)

A simple rule for this game was that the last definition wins. I
reversed two statements, keeping all the words, the question, the
three spots and everything else identical. Every name was new. When
the change was in the middle of three clues, **none of the six models
got both orders right in even one pair**. That is a count of successful
pairs. It does not require that the two wrong replies be identical.

One part of the model had been designed to fit together all the clues
it heard. Holding the signals fixed and reversing them changed that
fit by less than two quadrillionths. Other parts of the model can
still carry order, and the strength of a signal can vary with history.
But quieting a connection that had already learnt a word left very
little room to change its meaning.

I changed one line of the mathematics on every turn, keeping a
previously used connection more open to new evidence. No new training.
All six models then got all **384 direct spoken changes each**. That
is the good news. Here is what happened when other facts depended
on the change.

| Complete spoken answers out of 384 | C1 | C2 | C3 | G1 | G2 | G3 |
|---|---:|---:|---:|---:|---:|---:|
| Three links, original | 186 | 167 | 187 | 133 | 188 | 169 |
| Three links, changed | 126 | 384 | 181 | 384 | 384 | 384 |
| Three against one, changed | 124 | 384 | 190 | 384 | 384 | 384 |
| Six links, changed | 83 | 344 | 137 | 370 | 371 | 366 |
| Three links, new wording, changed | 63 | 251 | 93 | 226 | 233 | 240 |
| Unchanged third chain, changed rule | 360 | 384 | 347 | 384 | 383 | 384 |

On the first example for C2, Giletuwo meant Ridopowi. Ridopowi
was first Rapubewu (red), then Facupidi (blue). The original circuit
answered red in both orders. The changed circuit said blue, then red.
Switching only one matrix of connections after the statements made
C2 follow the other history in 384 of 384 answers. Erasing it left
zero correct. It also reached and held the right spot on 383 trials
in normal use with the change. G1 had the right words on all 384,
but reached and held the spot just four times.

One difference is measurable before asking any question. C2 and all
three GRUs sent almost the same address for the two definitions.
Their median cosine similarity rounded to 1.000. C1 and C3 sent
different addresses, with similarities of 0.492 and 0.542. An
address that includes part of the old meaning can help combine clues
but make it hard to replace one. This association needs a causal test.

These were all six frozen H1R files. The added quarter of the address
in the update was my design. Both arms already had the same rule
for fitting a matrix, twelve readings, fixed letter connections,
attention, earlier speaking and hand supervision including the
endpoint, and the same simulated world. No parser or outside store
and no new labels. Swaps, erasure and a double precision reconstruction
were measurements only. No HC change enters the v1 candidate.

Both passed the arithmetic check and the direct spoken change.
Only G passed the deeper familiar speech, repeated clue, transfer
and retention tests. Neither passed new wordings, the full combined
movement mark or stillness. The GRU's six-link pass was the one
group prediction I got wrong.

[All figures](round2/results/HC/digest.txt) ·
[First C2 examples](round2/results/HC/HC_C2_examples.json) ·
[Protocol and assistance](round2/pass_marks_HC.txt).

## Rounding spoiled an answer the model could already give (QA)

**A single operation during use cost the circuit hundreds of whole
conversations.** In practice the model learned how much of a signal
from picture memory to mix into speaking and drawing. During use,
my implementation rounded that learned share to zero or one. I
tested the same six frozen models again, leaving the share as it
was during training on every message. There was no new training,
question detector or choice of answer.

Each count below requires twelve exact, complete replies, including
the names of a user and two pets invented for the test. The second
sample used new names and combinations. Its names were absent from
the first three Q1 panels for that seed.

| 1,536 exchanges in each row | Circuit rounded | Circuit continuous | GRU rounded | GRU continuous |
|---|---:|---:|---:|---:|
| Familiar phrases | 816 | 1,536 | 1,258 | 1,536 |
| Familiar phrases, second sample | 751 | 1,532 | 1,263 | 1,536 |
| Held phrases | 0 | 5 | 20 | 60 |
| Held phrases, second sample | 0 | 2 | 29 | 68 |

The third circuit went from 49 full exchanges to 512 out of 512
on the first row. When a user chose to tell a story, it first
replied “Okay, your dog's name?” and then correctly invited the dog
to tell a story. With the change it asked “Who is in our story?”
immediately. The information was usable. My inference code had
prevented the model from expressing it consistently.

Both designs benefited. The GRU reached every familiar answer but
missed the ten-point *gain* requirement because its second seed
was already over 90%. C passed the gain and quiet checks. Its quiet
pass surprised me. There were still 183 turns with contact among 73,728
across the four circuit panels. G missed the quiet check. Both
missed the new wording check as predicted. Even with the correct
arithmetic, familiar dialogue clearly overstates general conversation.
This test alone says nothing about keeping the earlier drawing skills.

[All counts, including every turn](round2/results/QA/digest.txt) ·
[First circuit 3 exchanges](round2/results/QA/QA_C3_result.json) ·
[Rules](round2/pass_marks_QA.txt).

## A person, two pets and a choice of activity (Q1)

The original experiment used the rounded signal. The user introduced
themself, named a dog and a cat, brought one pet along and selected
something to do. Four histories in a set cross which pet was visiting
with the user's choice. Same words otherwise. No assistant reply is
fed back. Each test conversation has three new names.

Before the lessons no model could greet both by name even once. The
circuits then gave the exact two-name greeting 1,534 times out of
1,536 in familiar wording. Transferring only the two fast language
matrices between histories gave the other history's complete greeting
**1,536 times**. Erasing them left zero right. The GRUs gave 1,488
right, 1,488 transferred and zero after erasure.

| Exact replies or histories per seed | C1 | C2 | C3 | G1 | G2 | G3 |
|---|---:|---:|---:|---:|---:|---:|
| All twelve with familiar wording /512 | 407 | 360 | 49 | 330 | 476 | 452 |
| All twelve with held wording /512 | 0 | 0 | 0 | 0 | 11 | 9 |
| Final four after 24 interruptions /512 | 402 | 477 | 410 | 343 | 511 | 389 |
| Separate short social answers /72 | 25 | 26 | 23 | 40 | 45 | 37 |

Only the second seed of each family passed the long check. Some
perfectly reasonable short replies can lose a point against a
single reference. Others are plainly confused. The third circuit,
for instance, replied “You are welcome!” to “Let's all tell a story.”

All seven group requirements failed in each family. I was wrong to
predict both would pass the full familiar exchange and the transfer
requirement. That requirement includes the full exchange. I also
expected the GRU to pass after interruptions. The rest of the group
predictions held. Earlier skills suffered too. Circuit 1 lost 12.76
points on six-link reasoning with movement. Circuit 3 lost 10.94 on
remembering all eight facts. GRU 3 lost 7.59 on paired follow-ups.
All six kept named pointing and the 12-stroke picture score. I caught
an error in my first score table. The agreed M2 comparison covers
234 paired items. I had included all 265. Correcting the subset changed
no decision. The largest loss on the paired items was 2.14 points.

**What was supplied.** Human-written templates, answer sentences,
turn boundaries and the earlier physical demonstrations. Mixed
lessons retain pen and movement targets, including when to draw.
The added social lessons use whole answers, with extra weight on
selected turns. No additional word, assigned name field, write,
selection, greeting or spelling label. The two existing spelling
sources, earlier picture circuit, association mechanism and all
other assistance from H1R remain. The pixels and positions belong to
the simulator. No social script or source of names runs at inference.
The transfers and erasures were diagnostic only. This is one
structured state of 128,235 values for C, 128,081 for G. 4,276,632
and 4,245,196 parameters respectively. Identical practice per
pair over 12,000 updates, 2,803,974 and 2,793,434 weights trainable.

[Q1 full results](round2/results/Q1/digest.txt) ·
[First examples and all 72 short prompts](round2/results/Q1/Q1_C3_social_examples.json) ·
[Before practice](round2/checks/Q1b/digest.txt) ·
[Rules](round2/pass_marks_Q1.txt).

## The name and the rest of the reply can move separately (TA)

I changed parts of a remembered subject and asked the same follow-up.
One question was about a deer and the other about a carrot. The words
“How big is it?” were identical. The distinction matters because the
model can earn the ordinary topic point by repeating a noun.

In the first circuit, the carrot reply said “A carrot is about 2 - 3
inches long.” When only the letters in memory came from the deer
conversation, that became “A deer is about 2 - 3 inches long.” In the
ordinary deer conversation, the very same model answered “A turnip is
a large animal.” This was the first qualifying pair. I wouldn't trust
that model to tell someone a fact.

Across three seeds, 109 pairs and two new openings per pair, the older
circuit mentioned just the right topic and finished 935 times out of
1,308. Exchanging only the letter columns cut this to 44. It used the
other subject 878 times. Exchanging everything else in those matrices
left 878 right. The corresponding GRU counts were 669, 12, 649 and
658. Two seeds in each family passed the copy check. I expected all
three circuits and was wrong. The first circuit missed the five-point
tolerance by about 0.28 points. Neither family passed the reverse test.

Next I removed the nouns from the two reference answers. I measured
which of the two possible pairings the speaker found more probable,
separately from generating its answer. Only **44 distinct pairs**
qualified. The plan required 50. These findings are provisional.
The circuit preferred the original pairing on 177 of the 264 repeated
measurements. Swapping letters alone left 176. Swapping just the
other columns dropped it to 90. For the GRU these were 149, 143 and
119. That pattern suggests the model may use more than spelling when
it considers the rest of the sentence. Neither content test can pass.
I take no credit for having predicted those failures. Even a positive
result here would measure agreement with an uneven set of reference
answers.

These were the six unaltered I1R models. All inputs and earlier help
were the same for both families. The changes and comparison of answer
probabilities took place only in the experiment. Six topic pairs were
also in TH. [All counts](round2/results/TA/digest.txt) ·
[First examples and measurements](round2/results/TA/TA_C1_result.json)
· [Test rules](round2/pass_marks_TA.txt).

## The older answers were still there (TH)

**The model still had the old skill. A new signal interfered with
what it said.** I asked the original 234 follow-ups and made 327
more pairs. In each pair I changed the animal, object or other topic
in the opening sentence and kept the follow-up identical. Then I
measured the signal entering the speaker and removed only the share
coming from the new word associations. The model kept the same state.

Every earlier answer came back word for word, including the errors.
That held on all 888 questions on all three circuits and all three
GRUs. This was a diagnostic intervention. The normal H1R model still has
the interference. None of the three circuits gave the new input even
half the weight on any of the new paired follow-ups. A smaller share
was enough to change many answers.

The first circuit went from 158 pairs correct to 13 after the new
lessons. Removing the signal brought it back to 158. Here is the first
pair. Both follow-ups were “Can it swim?”

| Opening topic | Ordinary answer after H1R | Same state without the new speech signal |
|---|---|---|
| Llama | Yes, a mammal can swim. | Yes, a llama can swim. |
| Wolf | No, a young cannot swim. | A wolf is a strong animal that can swim, but not a fish. |

I was wrong about how the older circuit remembered the subject. I
expected the language voltages to carry it. Swapping them between
the two histories barely changed the counts. Swapping just the two
plastic language matrices took the first circuit from **398 to one**
correct subject in 654 replies. It used the other history's subject
393 times. Across seeds, the original circuit managed 398, 439 and
326 correct, against 270, 363 and 342 for the GRU. Neither cleared
the overall threshold. I predicted a circuit pass on S and V. Both
missed. Only the second circuit passed S and M individually. The
other group predictions for these two stages held.

The test gives credit for naming the subject, finishing the sentence
and omitting the other subject. It says little about factual accuracy.
For example, the old beaver answer was “A beavers has 6 legs.”
Restoring that sentence counts for the intervention and would be a
bad answer to the user. These 109 topic pairs use three new openings
each. They are repeated measurements.

### What came back during normal use after Q1

Without any intervention, all three circuits recovered the subject
on 75–79% of the 234 old follow-ups. The three GRUs scored 54–77%.
Only 16, 16 and 12 of the circuit replies were exact, against 11,
13 and 14 for the GRUs. One short reference can be wrong or reject
a good answer. Neither score proves the model gave useful advice.

The new introductions tell a different story. The circuit answered
both halves correctly in 70, 142 and 58 pairs of 327 after Q1. The
earlier I1R scores were 158, 171 and 136. GRUs went from 83, 144,
127 to 50, 107, 46. Swapping the fast language matrices again changed
which subject was named. For example, the second circuit dropped
from 397 correct to zero out of 654 and used the other subject
391 times. Swapping only its language voltages left 390 right.

None of the new pair, exchange or recovery criteria passed for
either family after Q1. I predicted those failures correctly. The
sharp rise in the familiar test by itself would have given a false
impression of how much the model had recovered.

[All stages](round2/results/TH/digest.txt) ·
[Unselected examples](round2/checks/THb/TH_H1R_C1_examples.json) ·
[Registered marks](round2/pass_marks_TH.txt).

## The way it stores clues can do some of the work (HP)

**Two circuits trained on the same kind of problem found very different
ways through it.** I noticed this after seeing part of H1R. I published
the explanation I wanted to test, then used new stories. On each one
there were six links from a made-up word to a colour. The model never saw
its earlier answers or the answer key as input.

The first circuit got **298 of 384** right with one reading of memory,
including the spoken answer and actual reach. It got 188 with twelve.
When I kept all the signals it had written but removed the way they
affected each other, the one-reading score dropped to **34**. When I
exchanged just the first reading between two stories, it followed the
other story on 298 trials and its own on only two.

An example of why this could work. When “Vala means Dori” and “Dori
means green” both store some information about Dori at the same
connection, fitting the second fact can change what comes back for Vala.
In C1, the right final colour statement contributed more strongly in
absolute terms than the other two colour statements on 376 of 384
questions. Fitting each write independently reduced that to 119.
I could reconstruct the stored connections from the original signals.
The largest discrepancy for any model, matrix or first read was below
one millionth. The model never saw that reconstruction.

The second circuit got zero joint answers with one reading but **384
with twelve**. It also got 384 at nine links with twelve readings.
Its first read showed little evidence of the final colour. The third
circuit often had evidence of the right colour after one reading but
achieved only 28 joint successes. The GRUs scored 0, 0 and 6 after one
reading, then 0, 364 and 384 after twelve on these six-link stories.

The full pattern **did not generalise**. The first circuit succeeded
on only 19 of 384 nine-link trials with one reading. The storage effect
is interesting in part because a *designed* mathematical operation can
do useful work if the learned signals overlap. Both arms had that
operation. This is no evidence that the charge rule alone can solve
a chain, or that this way of storing it is the better strategy.

All published HP predictions held. E alone passed across three seeds
on both arms. C1 met its separate predictions F, I, X and D. Each
model is an unchanged H1R endpoint. One reading applies to each of
the final two requests. All earlier turns still use twelve. The
independent-fit control keeps the norm of the original signal. The
exchange changes only the product read from the stored map. Neither
is used during ordinary operation.

[Counts and influence by link](round2/results/HP/digest.txt) ·
[Prior observation and predictions](round2/pass_marks_HP.txt).

## Knowing where the target is and stopping there (HD)

G1 located the right spot within 1.5 pixels on **384 of 384** fresh
six-link trials. The hand held there just **twice**. Even giving it
the exact position left the score at two. Zeroing the hand's own
motion state before each tick raised it to **376**. Its median final
error fell from 4.52 to 0.39 pixels. Eight unintended presses remained.
This strongly implicates motion feedback for this particular failure.

The first and third circuits had a different problem. They chose an
accurate position on 225 and 198 trials. Giving them the true location
still only led to 241 and 203 held reaches, up from 194 and 183.
Replacing the location leaves the strength of the command, drawing
state and other movement signals intact. Clearing the hand voltage
gained just one in each. C2 was already at 384. G2 and G3 held 368
and 384 respectively. Suppressing competition from grey stroke sensing
changed no held score in any model.

No HD grade passed for C. G passed P and M. I was wrong to predict
P and H for C and a miss on M for G. M scores only runs below 80%
before intervention, which here means one GRU. This is a diagnostic,
not permission to reset the state at runtime. All six are unchanged
H1R models. Only the H control gets a teacher position. The instrumented
reference reproduced the ordinary state and movement exactly.

[Scores and all counts](round2/results/HD/digest.txt) ·
[Rules and motivation](round2/pass_marks_HD.txt).

## It can say a colour and act on it, at a cost to conversation (H1R)

**All three circuits passed the three-link test.** On a fresh set they
gave the exact spoken answer and held the pointer at that colour on
1,144 of 1,152 trials. New names and new screens, familiar phrasing.
The GRU did this 754 times. With new wording the counts dropped to 419
and 203 respectively. The circuit also pressed the pen on 131 of
those 1,152 new-wording pointing requests. There was movement during
the clues in 289 of the fresh familiar three-link trials.

**Ordinary follow-ups suffered badly.** On the old topic test the
circuit went from 82%, 76%, 78% to 21%, 25%, 37%. The GRU ended at
11%, 25%, 22%. All six missed the three-point limit. Familiar paired
corrections, 8/8, the separate named reaches, pictures and the six
mixed tasks were back within tolerance. The cost to conversation makes
this a poor choice for the preview on its own.

How many times should it think? These are correct words **and**
movements out of 384 on the six-link test. Only one to three links
were present in practice. The hand must stay within 1.5 pixels for
the final ten ticks. All models still get twelve ticks per statement.

| Paired run | C, one reading | C, twelve | G, one | G, twelve |
|---|---:|---:|---:|---:|
| 1 | 298 | 184 | 0 | 3 |
| 2 | 0 | 384 | 2 | 376 |
| 3 | 26 | 171 | 6 | 384 |
| 1, fresh | 307 | 192 | 0 | 2 |
| 2, fresh | 0 | 384 | 0 | 371 |
| 3, fresh | 35 | 155 | 4 | 384 |

The GRU said the six-link answer correctly on **every** history here.
Its first run rarely held the pointer there. In the separate
intervention, circuit 2 and GRU 3 each followed all 384 paths through
the expected words. Exchange just the third reading between partners
and all 384 answers and reaches changed to the partner's goal. Silence
the learned inner unit in those runs and both still got all 384.
Flatten the designed signal saying how strongly a key is stored and
both got zero. The first and third circuits matched **zero** complete
six-link paths by the same nearest-word measure. More readings helped
one of those circuits and harmed the other.

Only D passed for C and only U for G. I wrongly predicted passes for
S, T, A and the gain test for both, U for C and D for G. Neither passed
any of the separate attribution gates. I overpredicted F, P, X and O
for both arms. These are failures across three seeds even when a
particular model does well.

[Original, fresh and decisions](round2/results/H1R/comparison.txt) ·
[Retention](round2/results/H1R/digest.txt) ·
[Internal readings](round2/results/H1R/readings.txt) ·
[Training choices](round2/pass_marks_H1R.txt). Same H1 inference
with 4,276,632 parameters for C and 4,245,196 for G. Both retained the
hand-designed storage rule. During practice only, an additional loss
on the eye used the demonstrated final location. The movement projection
was restarted, weaker commands were rehearsed and the phrasing broadened.
These changes were tested together. No new state or runtime rule.

## Before the conversation lessons (Q1b)

A model could repeat a new name without knowing what to do with it.
In the first example C1 correctly repeated that the dog's name was
Kuni. On hearing “My dog just walked in,” it said “Okay, your dog's
name is walked.” It did not greet Kuni and the user.

All six models got zero exact two-name greetings out of 512 familiar
exchanges each. None completed a whole exchange correctly. All scored
zero out of 72 on the new everyday replies. Exact scoring rejects
reasonable alternatives too. “Hello!” can be a good answer to
“It's morning, hello!” even though it misses the particular reply
in the test. I predicted both arms would miss the familiar gate.
[Baseline scores](round2/checks/Q1b/digest.txt) ·
[First examples](round2/checks/Q1b/Q1b_C1_social_examples.json).
These are the H1R models just described with no changes for this task.

## It can learn overnight without a topic list, if it keeps enough information (N2R)

The same network already produces a pattern for the kind of information
it wants and a strength for writing. I let it add up which of those
signals were active together. At night it used those sums to teach its
slow connections. The next process received only the updated weights.

**The registered compressed version failed. The full version in the
comparison worked much better.** Both used exactly the same activities.
There was no list of questions to rehearse in either update.

| Across three seeds and three sets of owners | Circuit, six directions | Circuit, full | GRU, six | GRU, full |
|---|---:|---:|---:|---:|
| First morning, exact answers /576 | 352 | 576 | 382 | 576 |
| Withheld phrasing, correct word /1,152 | 686 | 1,117 | 754 | 1,142 |
| Second morning, kept /288 | 153 | 279 | 162 | 276 |
| Second morning, changed /288 | 288 | 288 | 288 | 288 |

The full versions passed the registered memory thresholds on every
seed and panel. **One earlier skill slipped too far.** C3 lost 3.098
points on conversational follow-ups on the original sample. The limit
is 3. The worst drop for G was 2.457. Remembering a name and using it
well in a conversation are still distinct abilities. These are 36
synthetic owner histories per arm, with repeated questions per fact.

Keeping only six directions also cost over ten points on first-morning
recall with the original guided rehearsal. The simpler unguided copy
without compression did well on that first morning too. This evidence
points to compression as a cause of the earlier loss. It gives little
reason to credit the new activity fit alone. The simpler copy was
tested for one night. No second-night comparison with it.

The primary versions preserved earlier scores within tolerance but
missed first morning, wording, second morning and guided comparison.
I wrongly expected an improvement of five points over N2 for both,
and a first-morning pass for G. All six extra predictions about the
comparisons were right in both arms.

[Scores by owner group](round2/results/N2R/digest.txt) ·
[Registered rules](round2/pass_marks_N2R.txt). The two accumulated
arrays per bank add 12,288 state values during the day. They are
discarded at night. The regression, sleep time, key transform and
rank limit are designed. No new target, text storage, answering model
or daytime change to the I1R speech, vision or hand rules. This was
a separate sleep experiment. It does not run in the K1 preview.

## Following a chain takes time (H1 and HX)

Tell it “Vala means Dori.” Give it more links in random order
ending at a colour. Then ask for that colour, and ask the hand to
move there. At practice the chain stopped at three. In the test we
went as far as nine. Changing two links in the middle kept every word
but changed the answer. Names and target locations were new.

**More internal steps helped it say the answer. It usually failed
to act on it.** Counts out of 384 trials per seed.

| Test | Circuit | GRU |
|---|---|---|
| Three links, spoken | 369 / 384 / 384 | 384 / 384 / 384 |
| Three, unfamiliar wording | 106 / 127 / 165 | 156 / 148 / 236 |
| Six, just three internal steps | 129 / 0 / 0 | 0 / 10 / 0 |
| Six, full twelve steps | 317 / 384 / 384 | 384 / 384 / 384 |
| Six, both words and movement | 98 / 128 / 128 | 6 / 128 / 250 |
| Nine, spoken | 285 / 381 / 382 | 258 / 384 / 382 |

The circuit got **zero of 576 pairs** right on both outputs at six
links. The GRU got 62. Both passed the unknown test. Both lost earlier
skills. C1 dropped from 224 to 97 familiar correction pairs, G1 from
218 to 93. I predicted passes on three and six links, extra time and
memory transfer for both. All four predictions failed. These require
words and movement together.

### What the repeated computation contributes

We followed each internal reading on a new sample. We then took the
value just after link three from the paired history. Nothing else
moved across. On six links, C said the donor's answer 320 / 384 / 384
times and its original answer 31 / 0 / 0 times. G said the donor's
382 / 384 / 384 times and its original zero. The circuit's internal
reading was closest to the correct word at **every** step up to the
answer on 272 / 384 / 384 trials for both requests. G got all 384
each time. Even the movement request can carry the right information
internally and fail at the hand.

On this sample, resetting the inner voltage or GRU between reads
barely changed spoken success. Removing its outgoing signal completely
left 303 / 378 / 384 correct replies for C and 369 / 382 / 384 for G.
Making the supplied signal about whether a connection was occupied
constant left 15 / 0 / 0 and 0 / 0 / 0. Repeated use of the changing
connections mattered. There is little sign here of the extra internal
recurrent cells doing the main reasoning. The tests are artificial
changes to a trained model. They cannot prove a part is unnecessary.
No HX mark passed. I was wrong on F, P, X and O for both arms.
Each depended on the failed words-and-action requirement.

### Help built into this result

One I1R model plus two 128 by 128 plastic arrays within its state.
Designed letter codes, position bias, least-squares update, occupancy
signal, twelve reads, learned blend into voice and movement, fixed
inhibition of drawing when the blend dominates. Earlier weights frozen.
No list of links, colour labels for the hand, read or write targets,
working transcript or second answerer. Training used full answers and
move, velocity and pose demonstrations. Inherited design and labels
from [I1R](round2/README.md#what-is-in-the-model). C 4,276,632
parameters with 443,487 trained, G 4,245,196 with 443,410 trained.
[All H1 scores](round2/results/H1/digest.txt) ·
[Internal changes](round2/results/HX/digest.txt) ·
[First pair, circuit](round2/results/HX/HX_C1_examples.json) ·
[First pair, GRU](round2/results/HX/HX_G1_examples.json).

## Sleeping without being told what to rehearse (N2)

I expected both first-morning tests to work. **Both failed.** Without
a list of topics, the circuit recalled 39 / 16 / 42 of 64 familiar
answers, and the GRU 40 / 37 / 52. The same live memories had 64 / 62 /
64 and 64 / 64 / 64. With four new owners per seed the cold counts were
39 / 41 / 50 and 50 / 53 / 55. The changes usually stuck on the second
morning but older facts were lost.

Each bank kept only the six strongest directions of its own activity.
It projected the result into its existing slow connections, then
discarded the live state. Even keeping over 95% of the squared signal
on average over the two nights did not preserve enough information for
the words. This is a designed mathematical rule. It adds no new weights,
state or practice to I1R. No text, key to the answers, topic lists or
external storage in the overnight update. Separate processes woke up
from weights alone. All I1R design and earlier supervision still apply.

I also expected both to preserve earlier skills and G to pass new
phrasings and night two. Those predictions were wrong. Only the
compression and unchanged-weight checks passed across every seed of
either arm. [All comparisons](round2/results/N2/digest.txt) ·
[Design and assistance](round2/pass_marks_N2.txt).

## Learning to keep a fact while using it (I1R)

**The circuit went from 1 complete session in 384 to 369.** The GRU
went from 1 to 251. They practised alternating conversation and action
while keeping the same memory. No new connection, external rule, hidden
label, pause or reset. Both remembered the name and corrected colour
perfectly at the end of every trial on two samples.

| Out of 128 per seed | Circuit | GRU |
|---|---|---|
| Six checks on original sessions | 113 / 128 / 128 | 0 / 128 / 123 |
| Six checks on fresh sessions | 104 / 128 / 128 | 0 / 128 / 119 |
| Fresh, also quiet in every pause | 104 / 126 / 128 | 0 / 74 / 118 |
| 30 turns, all eight facts with familiar wording | 128 / 123 / 128 | 126 / 125 / 128 |
| First set of new statements and questions | 111 / 112 / 109 | 127 / 121 / 117 |
| Second set of new statements and questions | 94 / 40 / 99 | 62 / 39 / 73 |

The six checks are both targets, exact summary, all twelve strokes
and both later facts. Tracing and quiet time also have their own
requirements. All three circuits passed the original continuous test
and improved by at least 64 histories. On fresh histories C1 found the
second named target 104 times. It needed 109. **I predicted a pass
and was wrong.** C2 made unintended pen contact during five of its
2,048 quiet stretches across both sets. The GRU failed both continuous
tests. In particular G1 had already struggled with tracing from pixels.

Both passed short facts, two nights and the complete requested picture.
The circuit passed V10 again. It held within one pixel on all 1,152
single targets and reached all 1,152 familiar named targets. Shuffling
the word signal reduced named successes to 415. Both missed the stricter
combined grade. C3 named the visible colour 300/384 times, below 90%.
G2 reached 320/384 targets with new phrasing, below 85%.

The circuit got the subject of a follow-up right 82.48, 76.07 and
77.78% of the time, against 55.13, 67.95 and 81.62% on the GRU.
The full reply matched the reference in only 16, 16 and 13 of 234
cases for C, and 9, 11 and 11 for G. An exact match is stricter than
a good answer. The circuit stayed within three points on the paired
older subject scores. On the broader M2 sample C2 lost 3.40 points
against its pre-facts score. G2 lost 3.42 on the paired follow-ups.
Both models missed the longer and differently worded conversations.
The earlier punctuation overlap on the second follow-up panel still
applies. The long 30-turn score is a separate test.

After the first restart C got 190/192 and G 192/192 familiar answers.
On the second morning the primary group got 48/48 unchanged and 46/48
changed for C, 48/48 for both on G. These use N1's guided rehearsal.
The other wrong predictions were passing combined words and hand for
both, quiet picture editing for C and prior talk retention for G.

[Full grades and forecasts](round2/results/I1R/candidate.txt) ·
[Mixed sessions](round2/results/I1R/continuous.txt) ·
[Language](round2/results/I1R/dialogue.txt) ·
[Additional forms](round2/results/I1R/additional.txt) ·
[Locked revision and inherited design](round2/pass_marks_I1R.txt).

## An offline preview (K1)

All six files [matched their research originals](round2/results/K1/digest.txt)
on CPU. Each comparison used eight held messages and 1,424 hand ticks.
Restoring the private state after five messages gave identical replies,
movements and final state. Both parity predictions were correct. The
default C1 file is 15,807,597 bytes. Its simulated hand works in the
local window only. Save and restore are deliberate, separate from
learning overnight. Preview packages live in
`~/Documents/data/chatgpt-v1/round2/preview/I1R`.

## Acting on a fact can spoil it (I1 and IX)

**Each model finished just one of 384 uninterrupted histories with
all six checks right.** The same file and state carried a conversation
through 900 ticks of pixel tracing, two pointing requests and a picture
it planned in words. It could see its own ink. No restart or swap
between activities. Six checks means both targets, exact summary,
all twelve strokes and two facts after drawing. Tracing and stillness
have their own grades.

| Continuous session, out of 128 | Circuit | GRU |
|---|---|---|
| Reach the corrected favourite | 74 / 127 / 128 | 0 / 111 / 115 |
| Reach a different named target | 106 / 117 / 124 | 3 / 120 / 119 |
| Say the resulting picture exactly | 128 / 127 / 128 | 128 / 128 / 128 |
| Complete the picture | 38 / 12 / 17 | 47 / 118 / 99 |
| Recall the dog's name | 128 / 128 / 111 | 126 / 128 / 127 |
| Recall the favourite colour | 5 / 6 / 0 | 35 / 0 / 1 |
| All six | 1 / 0 / 0 | 0 / 0 / 1 |

The [first circuit's actual exchange and movements](round2/results/I1/I1_C1_sequence_examples.json)
include “Your favourite colour is Go.” Another answer used the colour
of the last target instead. It traced 98% of shown strokes in each
seed. The second seed also made contact during 7 of 1,024 quiet periods.

### Where it breaks

In the [replay](round2/results/IX/digest.txt) we asked the same
colour question from copies of the state at different moments.
All three circuits knew it 128/128 times as soon as it was corrected.
Just asking the model to go to its favourite colour reduced later
recall to **33 / 61 / 0**. The GRU fell to **60 / 0 / 19**. Restoring
only the fast language memory connections at the final question
recovered all 128 for every model on both samples. Restoring the
main feedback voltages instead recovered little. Both passed K.
The replay omitted motion ticks, which do not feed the language cells.
Its input hashes and original late speech counts matched the live run.

There is also interference in the picture memory. A copy with just
those connections cleared before planning made 127 / 94 / 109
pictures on the blank W1 canvas. Intact copies made 38 / 12 / 17.
GRUs went from 116 / 118 / 100 to 123 / 128 / 121. My prediction
of a circuit pass was too strong. C2 only made 88 of 128 starting
from rest, below the required 80%. Both missed P. No such erasure
or restoration is part of the product.

### What survives in the same model on separate tests

Both passed short facts, earlier topic checks, combined language and
pointing, a whole picture from one request and the two-night test.
On the first morning C recalled 190/192 familiar answers and G
192/192. With changed wording C got 371/384 and G 375/384.
On the second morning with the fixed owners C kept 48/48 and took
46/48 changes, G 48/48 on both. These trials saved only weights.

On 1,152 single-target screens C finished within one pixel on all,
G on 1,151. Both stayed still on every blank. The circuit also
passed all the V10 tracing marks, including the withheld ring.
Neither passed the full long or reworded exchanges. The circuit
beat my predictions on the topic test and delayed follow-ups but
missed five expected picture-editing passes. I underestimated the
GRU on voltage transfer and conditional editing, delay and transfer.

[Candidate and all forecasts](round2/results/I1/candidate.txt) ·
[Original design](round2/pass_marks_I1.txt) · [Diagnosis](round2/pass_marks_IX.txt).
One file per arm and seed. C has 3,833,145 parameters and 95,350
state values, G 3,801,786 and 95,191. The only addition to F1R was
its matching E1R retina, plus the designed colour separation and
priority for avoiding retracing the model's own ink. Earlier practice,
labels and [designed parts](round2/README.md#what-is-in-the-model)
still apply. No outside response or persistent helper.

## Which fact did “actually” change? (F1R)

The circuit solved **590 of 672 pairs** with familiar language, up
from 413. Each pair needs eight complete answers. The GRU went from
552 to 585. Changing the question just before “Actually, it's …”
has to change which of two people or things gets the new name.
All values are held out. This is a fairly specific form of reasoning.

| Pairs with all eight right, out of 224 | Circuit | GRU |
|---|---|---|
| Familiar, original histories | 176 / 220 / 194 | 174 / 217 / 194 |
| Familiar, fresh histories | 175 / 216 / 200 | 167 / 222 / 190 |
| After 24 interruptions, original | 182 / 215 / 201 | 164 / 220 / 195 |
| After 24 interruptions, fresh | 185 / 216 / 193 | 163 / 212 / 189 |
| Changed wording | 119 / 209 / 132 | 160 / 146 / 202 |
| Further changed wording | 117 / 163 / 134 | 75 / 102 / 164 |

**One wording was too close to practice.** The second test used
“Repeat what I told you please.” The earlier practice pool had the
same words ending in a question mark. The original check kept
punctuation. A [stricter check](round2/social_panels.py) found this
in 35 / 36 / 35 of 224 pairs. Treat that panel as only partly
new. It failed either way. Even granting all 117 successes on C1
and all 75 on G1 to the other 189 pairs leaves both below 70%.
This affects the follow-up experiment and later repeats of that
panel. It does not apply to the 30-turn memory tests below.

Both passed familiar pairs, interruptions, short memory, transfer and
the earlier topic test. Swapping just the main feedback voltages on
the first sample sent both immediate answers to the other history
400 / 443 / 402 times out of 448 for the circuit, 390 / 439 / 411 for
the GRU. Neither ever gave both original answers after this exchange.
This is evidence that the context in those internal cells matters.
The same controls are absent from the running model.

**Both missed full long recall, earlier skills and new phrasing.**
The circuit got all eight right in 123 / 122 / 128 of the 128 familiar
long sessions. On two sets of withheld statements and questions the
counts were 100 / 108 / 111 then 98 / 47 / 79. GRU scores were
124 / 128 / 128, 126 / 122 / 111 and 76 / 41 / 76. One bad seed is
enough to miss the mark. Every model recovered all 384 colour reports.
The circuit still lost 9 to 28 points on familiar edits to drawings.
I underestimated the circuit after interruptions, and overestimated
both long tests and the GRU's improvement over F1. Only the circuit
halved the remaining errors or met the high-score exception on all seeds.

**Why it still needs conversation work.** The circuit could mention
the right subject in 76–83% of follow-ups. It spoke the exact reference
in just 16 / 16 / 11 out of 234. Many other answers could be valid,
and the reference text contains mistakes. The [eight ordinary prompts,
every reply](round2/results/F1R/greetings.json) show some unambiguous
problems. “Good afternoon!” got “I don't have a great source of veggies!”
from C3. The first GRU answered “Good Good Good animals.”

[Plan](round2/pass_marks_F1R.txt) · [Original](round2/results/F1R/dialogue.txt) ·
[New forms and predictions](round2/results/F1R/additional.txt) ·
[Other skills](round2/results/F1R/digest.txt). Same F1 network.
Paired practice and earlier art and colour replies. Restored W1R word
embeddings and held them still. No label for the topic, decision to
write or spelling. No extra inference state or answer selector.

## Keeping a correction and explaining it can come apart (F1)

Two facts, then a question. The next message changes something
without naming the topic. It is identical in the two histories.
We check the acknowledgement, an unnamed repeat, and the two
facts after ordinary chat. All four must be exact in both histories.

| Both histories correct out of 224 | Circuit | GRU |
|---|---|---|
| Familiar wording | 118 / 165 / 130 | 142 / 212 / 198 |
| New wording | 12 / 44 / 7 | 52 / 105 / 133 |
| 24 interruptions | 92 / 139 / 118 | 136 / 209 / 191 |

**A revealing mistake.** The first circuit heard a teacher's name
then a cat's. After a question about the teacher the user said
“Actually, it's Gevarene.” The circuit replied “Okay, your cat's
name is Gevarene.” It then correctly answered that Gevarene was the
teacher and Cisuwizu the cat. This circuit got 448 of 448 explicit
checks of the changed fact right, yet only 370 immediate
acknowledgements. [First pair on every panel](round2/results/F1/C1_follow_first.json).

Swapping only the main feedback voltages redirected the next two
answers together 320, 387 and 322 times in 448 circuit trials, and
351, 432 and 418 for the GRU. The registered inference also requires
success before the swap. Only one circuit and two GRUs qualified.

**Both pass short and long recall and the earlier talk test.**
Circuit sessions with all eight facts right were 101 / 115 / 120
of 128 on familiar forms and 79 / 94 / 89 with new statements and
questions. GRU scores were 120 / 125 / 126 and 120 / 119 / 113.
Both methods exceeded my long recall forecast. Different withheld
forms from an older panel still hurt, with only 54 / 49 / 54
for the circuit and 79 / 53 / 103 for the GRU. The circuit named
the earlier topic 75–81% of the time but repeated the corpus's
exact follow-up answer only 13–18 times out of 234. The latter is
a strict string comparison with sometimes faulty answers.

Both methods missed the complete exchange and previous skill
requirements. I overpredicted familiar replies and voltage transfer
for the circuit, familiar and delayed replies for the GRU. All six
still drew the 192 held pictures requested in one sentence, but
three never acknowledged them correctly. Conditional drawing also
declined. Circuit seed two could name a coloured spot on just
161/384 screens. A change to language weights alone can hurt action.

[Speech, every control and forecast](round2/results/F1/dialogue.txt) ·
[Retained skills](round2/results/F1/digest.txt) ·
[Plan](round2/pass_marks_F1.txt). Same W1R model, hand-designed
language practice and word loss alone, no reference, storage or
spelling labels, no history outside the model.

## A decision in shared memory can change both outputs (W1R)

**1,152 of 1,152 pairs** passed for the circuit on familiar forms
across two samples. Each pair has two conversations. Both need an
exact sentence and all twelve strokes. Every final combination is
absent from training. The GRU passed 1,127 pairs. This is strong
evidence for the ability in both systems. It gives no basis for
claiming a general circuit advantage.

For example, the first fresh pair for circuit seed one starts with a
flower and cloud. Then one user asks for a **boat**, the other for a
**tent**. Both say “If there's a boat, add a tree.” The first model
response to the summary question was “A boat, a tree and a cloud.”
The second was “A tent, a flower and a cloud.” Both drawings passed.
[Check the actual turns and pen paths](round2/results/W1Rf/C1_first.json).
The world allows one item from each of three families. Adding a tree
replaces a flower under that convention. Open-ended additions and
free placement remain untested.

| Pairs right /192 per seed | Circuit | GRU |
|---|---|---|
| Familiar | 192 / 192 / 192 | 188 / 192 / 184 |
| Fresh histories, familiar forms | 192 / 192 / 192 | 184 / 192 / 187 |
| After 24 unrelated questions | 192 / 151 / 192 | 183 / 192 / 172 |
| Same delay, fresh histories | 192 / 167 / 191 | 188 / 192 / 177 |
| First withheld forms | 170 / 161 / 171 | 105 / 177 / 84 |
| Further withheld forms | 71 / 90 / 112 | 117 / 145 / 123 |

**What carries the decision?** I exchanged only the new plastic
connections after the edit. All 2,304 circuit histories then
followed the donor in both speech and movement, zero followed
the recipient. The GRU passed the same causal check. Ordinary
inference has no intervention.

The circuit passed D, C, L, A, Q and R, recovered pointing and
far exceeded the 40-point gain requirement. It also passed the
first wording panel, better than predicted. Both missed the
second, so neither passes N overall. Early ink on unfamiliar
sentences also remains a problem. On the first withheld panel,
C3 kept the pen up in only 159 and 161 of 192 histories per branch.
The registered quiet grade covers D, C, chat and comments.
The GRU unexpectedly passed C, L, A and the gain, and unexpectedly
missed retention after losing 5.13 points on one follow-up seed.

There is a cost. Earlier familiar all-eight memory fell to
77 / 46 / 51 sessions, and the previously unseen questions to
43 / 37 / 33. One success can displace another. F1 will check
whether the same model can learn to resolve an unnamed correction
and keep its earlier skills.

I sharpened three existing signals, changed practice wording, brought
back older negative examples, and weighted errors more strongly,
especially at stroke starts. Same parameter and state counts as W1,
same manual parts and supervision. The changes were bundled, so we
cannot attribute the gains to any one of them. W1R and F1 share a
rental. The invoice is reported once after release.

[Registration](round2/pass_marks_W1R.txt) · [Paired gains](round2/results/W1R/paired.txt) · [First sample](round2/results/W1R/digest.txt) · [Fresh sample](round2/results/W1Rf/digest.txt)

## The circuit can explain a change it struggles to draw (W1)

Two conversations differ in a single early word. They then receive
the same conditional request, such as “If there's a boat, add a
flag.” Both branches finish with combinations never practised.
We ask for a full sentence and, separately, a drawing. Neither
final request contains an object name.

| 192 pairs per seed, familiar forms | Circuit | GRU |
|---|---|---|
| Right sentence, change needed | 192 / 192 / 190 | 192 / 192 / 192 |
| Right sentence, leave alone | 192 / 192 / 192 | 192 / 192 / 192 |
| Whole picture, change needed | 25 / 37 / 22 | 0 / 9 / 0 |
| Both outputs right in *both* histories | 20 / 21 / 8 | 0 / 4 / 0 |
| Same test with new wording | 0 / 6 / 2 | 0 / 1 / 0 |
| Same test after 24 interruptions | 19 / 22 / 16 | 0 / 4 / 0 |

The circuits spoke the exact **sentence in 1,150 of 1,152**
familiar histories. The GRUs got all 1,152. With new forms this
fell to 403 and 413. On familiar requests all six models kept the
twelve separate strokes, yet many started too far from the target.
For example, C1 hit 2,000 of the 2,304 required starts when asked
for a change. Only 25 pictures passed in full.

Moving just the new plastic connections carried the spoken answer
with them. The picture requirement still failed, so I cannot give
the transfer test a pass. Both methods retained all 192 single
message drawings on each seed. Both lost some earlier pointing,
including 62 points on named colours for C1. The third circuit and
all GRUs missed direct edits. I wrongly forecast those passes and
both quiet outcomes. G passed quiet, C missed on its second seed.
Neither passed C, N, L, A or R.

I built an early and late reading of word activity, using its
effect on the existing paint projection. A 16-row plastic matrix
with learned addresses can change based on how well the first
reading matches its contents. The third word family, like all
others, always occupies the same place in the demonstration.
W1 keeps M1R's hand, timing, pen and drive supervision and adds
one dictionary entry for “windmill”. No label for truth, address,
role or which item to change. One voice and one hand. The input
clock separates user messages. There is no text history, condition
checker or drawing plan outside the network. The GRU gets the same
design. All six models are private. W1 settled at US$0.298 after the
initial US$0.221 estimate. The running total through W1 was US$1.341.

[Plan](round2/pass_marks_W1.txt) · [Counts and earlier skills](round2/results/W1/digest.txt) · [First histories and paths](round2/results/W1/C1_first.json)

## A 20 ms delay solves the tracing test (E1R)

With the same six sets of weights I let the pen finish moving to the
point where the eye had just decided to stop. It lifts on the next
tick. All circuit seeds passed every registered test on both full
panels. This is a **designed timing fix**, with no new learning.

| Started and finished a stroke | Circuit | GRU |
|---|---|---|
| Original V10 | 98.08 / 98.36 / 98.35% | 16.35 / 97.99 / 80.81% |
| Fresh V10 | 98.48 / 98.40 / 98.57% | 19.24 / 98.31 / 81.71% |
| Gain on original, in points | +8.82 / +8.17 / +10.58 | +0.27 / +11.33 / −3.75 |

The circuit started and finished every ring across both panels.
All 986 rings across six runs were outside practice. Two of the GRUs still
struggled. Their second seed shows that a GRU can do this too.
The number of attempted strokes differs with the model's actions.

I missed one prediction. All three GRUs passed the image-memory
check on the fresh panel. My other predictions held.

The sharp moving patch still mattered. Without it no circuit
finished a stroke in the fresh controls. On the second set of
controls, replacing the image held in the model with what it saw
as it drew took circuit completion from about 98–99% to 53–57%.
All the E1 manual parts and teaching below still apply. I added
one tick of contact at the model's own stop pulse. There is no
end marker supplied by the world. No test here establishes natural
movement, safe clicks or use of real desktop applications.

[Registration](round2/pass_marks_E1R.txt) · [Paired changes](round2/results/E1R/paired.txt) · [Original](round2/results/E1R/digest.txt) · [Fresh](round2/results/E1Rf/digest.txt)

## The eye can follow a line it has never practised (E1)

On V10's full pixel benchmark the three circuits **started every
stroke and covered a median of about 98%**. They started and finished
89.26%, 90.19% and 87.77%. We needed at least 90% on every seed.
This is a near miss. The GRU managed 16.08%, 86.66% and 84.56%.
One GRU had trouble even getting to the start.

| Original V10 score | Circuit | GRU |
|---|---|---|
| Median distance in pixels | .134 / .128 / .134 | 1.283 / .277 / .331 |
| Held rings started and finished | 90.13 / 90.41 / 96.00% | 11.90 / 91.91 / 94.03% |
| Quiet stretches with no press | 100% on all three | 100% on all three |

I withheld every ring. Arcs up to 300 degrees appeared in practice
and the held rings extend to 330 degrees. The circuit exceeded .90
median coverage on all seven shapes on every seed. Its weakest
finish rates were on triangles. I underestimated its performance
on rings and against the GRU. My positive GRU forecasts for starts,
tracing, finishing, shape coverage and both interventions were wrong.

**Remembering the original pixels matters.** On separate fresh
streams, replacing the stored picture with live pixels as ink
covered the line cut circuit completion from 87.50 / 88.81 / 86.26%
to 37.68 / 44.87 / 45.45%. Removing the local view took all three
to zero. Each run lasts the same time, so a model that finishes
more quickly gets more strokes. The proportions compare systems
in closed loop. They are not a matched sample of every later stroke.

I supplied the contrast calculation, spatial competition, holding
a picture during the approach, its duration, a moving 17-pixel
square view aligned by recent travel, six preceding positions and
a hold after lifting. Inside the model, the cells learned where
to start, where to look next and when to lift, from extra aim,
presence and movement targets drawn from the demonstrations. The
old M1 hand performed the motion. The official bench supplied only
pixels and the hand position to the policy. There is no outside
guide tracker. This measures a plain simulated canvas.

[Marks](round2/pass_marks_E1.txt) · [Scores by shape](round2/results/E1/digest.txt) · [Eye](round2/retina.py) · [Original bench wrapper](round2/eye_test.py)

## Changing the practice sentences fixed the picture test (M1R)

**All three circuits drew the whole requested picture in every
trial, even when both the combination and the way of asking were
new.** Across 16 distinct scenes, 12 attempts per scene and three
training runs, that is 576/576. I repeated it on six more reserved
forms with new pen starts. Again 576/576. The matched GRU scored
576/576 and 512/576. The counts include all the failures below.

| Further reserved language, scores by training run | Circuit | GRU |
|---|---|---|
| All 12 strokes right, per 192 | 192 / 192 / 192 | 160 / 160 / 192 |
| One different noun, new goal, per 192 | 192 / 192 / 192 | 160 / 160 / 192 |
| Same changed drawing judged against old goal, per 192 | 0 / 0 / 0 | 0 / 0 / 0 |
| Each unchanged object still complete, per 384 | 384 / 384 / 384 | 320 / 341 / 384 |

The revision kept the architecture, starting weights, number of
training updates, drawings and labels fixed. I varied how the
teacher put together requests and comments. The only difference
at test is the weights learned during practice. The earlier speech
and movement margins held on both models. None of the 384 ordinary
prompts per seed drew ink, and neither did the 192 held comments
about the three objects. I expected both systems to fail the extra
wordings. I was wrong on stroke accuracy and whole pictures for
both and about the circuit changing the right part.

**What the result means.** Each new picture combines three familiar
elements in their usual places. The hand makes the movements inside
a simulated canvas. The circuit learned to change the requested
part without spoiling the others. Timing, the original demonstrations,
the coordinate plane and a reading of its own ordinary movement
signal were supplied. It has yet to invent a layout, draw a new
object or do this on a real desktop. No comparison here proves
a general advantage over the GRU.

[Prediction](round2/pass_marks_M1R.txt) · [Original comparison](round2/results/M1R/digest.txt) · [Further forms](round2/results/M1Rf/digest.txt) · [All first trajectories by scene and seed](round2/results/M1Rf/)

## A whole picture from one request (M1)

Give the model a blank canvas and ask for a house, a tree and a
sun. It gets no locations, guide or further instruction. Three
training runs of the circuit drew **576 of 576** complete held
requests in familiar language. Those were 16 distinct scenes,
each tried 12 times per run with different starting pen positions
and noun orders. Each picture had to have exactly twelve strokes,
and each one had to start, cover the right path and lift near its
end. The GRU achieved the same score.

**A change of wording broke the result.** With the same 16 scenes
requested six new ways, neither model passed even one complete
picture. The circuit still made twelve strokes on every request.
The pen often moved a few pixels away from where it should have.
On the first seed median coverage was .994, yet only 800 of 2,304
strokes started within two pixels. A plausible-looking picture
can miss a strict test.

| New phrasing, out of 2,304 strokes per seed | Circuit | GRU |
|---|---|---|
| Starts within two pixels | 800 / 512 / 618 | 1,010 / 960 / 640 |
| All requirements met | 704 / 336 / 348 | 797 / 752 / 572 |

Changing just one name also failed. All earlier measured speech
and pointing scores held steady. Both kept perfectly still in
ordinary blank-screen chat, including every held comment about
three objects. I had wrongly predicted a problem with stillness
and expected better drawing on both, especially the circuit.
A tie at zero is no evidence of useful parity.

I drew the demonstrations in code. Each object has its own usual
place. The model learns one input-to-plan projection across all
1,408 ticks. The placement, timing and extra aim, availability
and decision labels make this considerably easier. I also took
one reading of its learned pointing command at setup, to avoid
assuming which voltage meant move. At test, only the running
model produced movement. No list of object names or paths is
available to it. This is limited recombination of familiar figures.

[Plan](round2/pass_marks_M1.txt) · [Full scores](round2/results/M1/digest.txt) · [Actual pen locations](round2/results/M1/) · [Teacher](round2/picture_book.py)

## One move is easier than a changing history (PX)

From the same history I asked all six possible questions separately.
The answers to one question could never help with another. This
used frozen weights and 384 fresh games per model, covering every
starting arrangement.

| Correct after one change, where the answer actually changed, per 1,536 | Circuit | GRU |
|---|---|---|
| P1 | 1,252 / 523 / 1,168 | 1,485 / 1,443 / 594 |
| P1R | 1,432 / 793 / 1,421 | 1,470 / 1,515 / 1,504 |

**Two revised circuits handled one change well.** They missed
the every-run mark. All three revised GRUs passed it. After six
changes the circuit got 759, 811 and 799 of 2,304 replies right.
A uniform guess averages 768. The GRU settled near that level too.

It was also hard just to recall the initial arrangement. On the
held start the revised circuit got 192, 119 and 64 of 384 right
before any change. The GRU scored 255, 363 and 202. I had expected
all six to pass. The two strongest word choices feeding the new
plastic links never picked both relevant words in the action
sentences. No revised run reliably activated the reflection only
on changes. This rules out my intended explanation of success.
It leaves open what the model used in the easier cases.

[Predictions](round2/pass_marks_PX.txt) · [All depths and signals](round2/results/PX/digest.txt)

## A way to change relationships did not teach the game (P1R)

For P1's one revision I supplied a form of plastic memory that
can exchange two learned directions. The network still had to
find the words to associate, decide when to change the connections
and generate an answer. I also introduced changes gradually, with
the first 1,000 updates spent on plain location questions.
Both models started again from L1R. No intermediate labels.

**Both still guessed.** On the reserved starting arrangement and
six changes, the circuit gave 367 correct final answers in 1,152.
The GRU gave 366. Guessing uniformly averages 384. In new streams
the totals were 364 and 389. Changing the last action, then asking
the same question, left the circuit right on both branches only
75 times out of 1,152 in the original test. The GRU managed 96.
Disabling the internal reflection changed the original totals by
just two answers for the circuit and zero for the GRU. No credit
for learning this operation.

I was wrong on both models for the main test, delayed questions,
paired moves, 24 changes and the predicted cost of removing the
new links or all plastic memory. Circuit retention also missed
by one seed. I expected both failures on paraphrases and after
96 changes. This closes P1, including its failures.

[Plan](round2/pass_marks_P1R.txt) · [Both sets of results](round2/results/P1R/digest.txt) · [Plastic links](round2/links.py)

## Following a situation described in words (P1)

**Both models lost track.** Tell the model where the dog, cat and
bird are. Each time, two animals trade places, or the occupants
of two colours trade places. Only after each change do we say
which animal or colour to report. The model has to generate a
reply on its own. All three animals and colours were familiar.
One starting arrangement was held back.

| Correct last replies per 384 games | Circuit | GRU |
|---|---|---|
| Six changes, reserved start | 116 / 113 / 126 | 141 / 137 / 144 |
| Six, no intervening questions | 125 / 120 / 128 | 132 / 139 / 137 |
| Six, reworded | 102 / 106 / 122 | 137 / 124 / 134 |
| 24 changes | 132 / 123 / 140 | 126 / 124 / 124 |
| 96 changes | 131 / 138 / 127 | 128 / 132 / 130 |
| Both answers right after changing only the last move | 8 / 0 / 20 | 34 / 33 / 1 |

A uniform guess averages 128. Neither model finished a single
96-change game with every answer correct. It is easy to give
a grammatical reply containing one of three familiar words.
These tests check whether it was the right word for that history.

This was the unchanged L1R architecture, including its word breaks,
learned attention and two matrices. Training examples included
earlier tasks and games of up to six changes. Only ordinary replies
were targets. The simulator kept the true positions for marking.
The network had no access to them. I expected the GRU to pass the
short and paired tests. I was wrong on both and on its earlier
skill retention, which passed. Circuit seed two lost ground on
the earlier long panel. The symbolic SX win does not transfer
automatically to a language task.

[Marks](round2/pass_marks_P1.txt) · [Scores](round2/results/P1/digest.txt) · [Scorer](round2/places_test.py)

## The plan and what the hand did with it (D1R and DX)

**One of three circuits drew all seven named shapes reliably.
The other two made none. The drawing gate stays open.** The score
is for all three training seeds. Finishing quickly allows more
attempts on the same timed test.

| Started and made | Circuit | GRU |
|---|---|---|
| Fresh wordings, size and orientation supplied | 0/434 · 0/434 · 1,082/1,082 | 443/773 · 0/434 · 0/434 |
| Original reserved world and requests | 0/432 · 0/432 · 1,064/1,064 | 556/824 · 0/432 · 0/432 |
| Words only, default position and size, per 448 | 0 / 0 / 448 | 364 / 0 / 0 |
| Perfect plan supplied to the same hand, per 448 | 0 / 0 / 448 | 448 / 0 / 0 |

For D1's only revision I taught the plan from clean examples,
including where to aim, whether to draw, whether any press remained,
and when to lower the pen. These extra targets came from practice
demonstrations. The model used its own learned choice and plan at
test, one internal clock and the existing pointing hand. There was
no shown path. All earlier speech and pointing scores measured in
this test stayed unchanged. Ordinary chat passed the pen and
movement limits. I was wrong about all positive drawing predictions,
including the perfect-plan control and matching the GRU.

**I misunderstood one of the circuit's own signals.** In a separate
diagnostic I gave each hand 384 new single spots. With its usual
command every circuit reached all 384. Forced high, the same wire
moved the third hand to all 384 and the first two to zero. Forced
low, the first two reached all 384 and the third reached zero.
I had treated a high voltage as “move” in every model. Each had
learned its own convention.

All three circuits selected drawing and aimed within a median
pixel in all 70 familiar and 42 new requests on the default plane.
For the GRU the new counts were 34, 30 and 35 of 42. Its second
hand reached just 169 of 384 at the nearer extreme, one reason
a simple sign switch is an incomplete fix. Both GRU misses were
against my forecast. This probe supplied no corrected signal in
a drawing test. The failed drawing scores stand.

[D1R marks](round2/pass_marks_D1R.txt) · [Drawing](round2/results/D1R/digest.txt) · [DX plan](round2/pass_marks_DX.txt) · [Signal measurements](round2/results/DX/digest.txt) · [First examples](round2/results/D1R/paths.json)

## A timing signal alone did not teach drawing (D1)

I expected both models to draw at least 80% of named shapes. **The
circuit started and made just 7 of 1,342. The GRU made 28 of 1,368.**
These are the looser three-pixel marks. Under the stricter test the
totals were 3 and 22. None of the six reached the drawing thresholds.

| Named requests on the CH3 canvas | Circuit | GRU |
|---|---|---|
| Started and made | 7/440 · 0/433 · 0/469 | 0/432 · 3/478 · 25/458 |
| Median coverage within 3 px | .127 / .248 / .571 | .000 / .486 / .002 |
| Made from only words and a common setting, per 448 | 0 / 0 / 5 | 0 / 15 / 17 |

Many pen locations repeat near the starting spot. Merely learning
when the pen should be down gave the hand little useful direction.
Speech and stillness on blank screens survived. Earlier pointing
collapsed for the second circuit and the second and third GRUs.
The old weights were frozen. A new signal into a frozen hand can
still change its actions. I was wrong about every positive drawing
forecast, about the circuit keeping up with the GRU, about zigzags
being hardest and about ordinary stillness failing.

Both networks used their exact J1R movement cells. They received
the shape as text once, together with a noisy start point, size,
direction and handedness. No guide was visible. The model stored
a 112-step plan and combined an imagined target with the visual
drive. I supplied timing, rotation, scale, reflection and a pen
output. Only replies and motor actions taught the new connections.
The seven shape families were practised. Angles and wording were
held out. The simulator scored the path and received every tick.
A second test fixed all settings and changed just the name.

[Original marks](round2/pass_marks_D1.txt) · [All scores](round2/results/D1/digest.txt) · [First pen locations by shape](round2/results/D1/paths.json)

## The voice and the hand use a shared memory (JX)

**One change inside the circuit moved both answers.** Give two copies
of the model the same history apart from one correction. One hears
that the favourite colour is now red. The other hears blue. After
unrelated conversation, ask what the colour is or ask the model to
move to it. Each question starts from a copy of the same state. No
answer to one question is available to help with the other.

Then transplant just the two matrices of connections that change
during a conversation. Leave every voltage alone. Do the voice and
the hand both follow the other history? After eight interruptions,
**yes on all 1,152 pairs for the circuit**. This is stronger evidence
for one shared memory than testing either behaviour by itself.

| Both answers followed the transplanted memory, out of 384 | Circuit | GRU |
|---|---|---|
| 1 unrelated exchange | 384 / 384 / 384 | 384 / 226 / 4 |
| 8 unrelated exchanges | 384 / 384 / 384 | 384 / 369 / 286 |
| 24 unrelated exchanges | 370 / 370 / 380 | 379 / 339 / 325 |

With no intervention both models passed at every delay. For the
circuit after 24 interruptions, 1,117 of 1,152 histories got both
answers right. The hand got every one right and the spoken colour
accounted for the losses. Transplant just the command voltages or
just the language voltages and **neither answer** followed the other
history in any circuit trial. The GRU met the shared-memory threshold
on every seed only at 24. Swapping command voltages alone changed
where the hand went on 128 of 384 short trials on its third seed.

I had predicted the command cells would briefly remember a name on
their own. That prediction and most of my forecasts about delays were
wrong. Both models have the same built-in capacity to change connections.
The results apply to one of three familiar colours under a familiar
question. They do not establish general reasoning. The paired forks
and interventions are scoring tools. Normal operation uses a single
state. No extra training, labels or state in the deployed computation.

[Plan](round2/pass_marks_JX.txt) · [All intervention counts](round2/results/JX/digest.txt) · [Test](round2/handover.py)

## What changed after practising quiet corrections (J1R)

**The revised circuit reached 1,152 of 1,152 targets named in six
fresh ways.** With the signal from words to movement shuffled, that
fell to 371. It stayed still through all 864 corrections in continuous
sessions. The same model still knew how to answer questions, but on
one seed it missed the long reworded conversation target. A second
seed moved in 17 of 384 ordinary conversations with spots on screen.

| Revised comparison | Circuit by seed | GRU by seed |
|---|---|---|
| Hold error in pixels, single spot | 0.47 / 0.47 / 0.47 | 0.45 / 0.45 / 0.42 |
| Fresh wording, out of 384 | 384 / 384 / 384 | 383 / 384 / 384 |
| Previous held wording, out of 384 | 384 / 384 / 374 | 384 / 368 / 384 |
| Corrected colour, out of 384 | 384 / 384 / 384 | 384 / 384 / 384 |
| Erase history just before asking | 14 / 0 / 0 | 1 / 36 / 2 |
| Actions in continuous use, out of 1,152 | 1,134 / 1,125 / 1,152 | 136 / 1,118 / 1,061 |
| Still in continuous use, out of 864 | 864 / 862 / 864 | 672 / 674 / 672 |
| Still on isolated ordinary questions, out of 384 | 379 / 367 / 383 | 381 / 367 / 382 |
| All eight reworded questions, out of 128 | 53 / 67 / 76 | 29 / 22 / 54 |

Both passed the short earlier-conversation comparison. The circuit
lost up to 4.27 points on follow-ups against the five allowed in J1.
It got all 384 single-target, visible colour and empty-screen checks
per seed. The GRU recovered on both sets of isolated requests, which
I predicted it would miss. Its continuous performance still failed on
all seeds. On the first seed even familiar commands often failed after
a switch. I wrongly expected both architectures to retain long sessions
and isolated stillness, and the circuit to pass overall.

No connections were added in this single revision. All twelve fits
restarted from the same starting points. We varied the order and angle
of motor practice, gave more weight to errors in slow movement, used
more instruction forms, made the model practise doing nothing when a
correction was the last message and lowered the initial effect of the
new voice link. That gives the same architecture a better result, with
16 more conversation examples per update. The tests do not identify
which training change mattered most.

[Plan](round2/pass_marks_J1R.txt) · [Primary results](round2/results/J1R/digest.txt) · [Paired prompts and additional checks](round2/results/J1R/paired.txt)

## One model can use a correction to guide its hand (J1)

Say “My favourite colour is red.” Correct that to blue, ask an unrelated
question, then say “Go to my favourite colour.” Three spots are visible.
In this test the same circuit that hears the correction, speaks and sees
the picture moved to blue. **It reached and held the corrected spot in
1,152 of 1,152 trials across three seeds.** Without the earlier turns it
succeeded just 43 times. The comparison GRU got 523 and one respectively.
The test establishes dependence on history. It does not distinguish which
of the model's memory signals carried the colour.

| Counts per seed | Circuit | GRU |
|---|---|---|
| Single target from pixels, out of 384 | 384 / 384 / 384 | 366 / 262 / 384 |
| Name one of three, familiar instruction | 384 / 384 / 384 | 74 / 252 / 80 |
| Same, scramble words-to-hand drive | 140 / 130 / 145 | 28 / 86 / 23 |
| New requests, six unseen wordings | 292 / 371 / 252 | 49 / 96 / 82 |
| Same, scramble words-to-hand drive | 97 / 118 / 89 | 11 / 26 / 39 |
| Recall a corrected colour | 384 / 384 / 384 | 94 / 252 / 177 |
| Same request, erase history | 19 / 24 / 0 | 0 / 1 / 0 |
| Say the visible colour or decline on blank | 384 / 384 / 384 | 384 / 384 / 384 |
| 12 consecutive actions per session, out of 1,152 | 1,009 / 1,114 / 1,016 | 170 / 375 / 496 |
| Quiet in the same sessions, out of 864 | 860 / 576 / 731 | 851 / 840 / 803 |

**One failure is especially important for a desktop companion.** When
a person simply corrected a colour, the second circuit seed moved on
every one of the 288 such occasions. On the third it moved 133 times.
Ordinary chat alone had passed the stillness test. Two circuit seeds
also missed the 85% line on new instructions. The GRUs struggled to hold
the selected point for ten ticks. The first GRU still signalled movement
in the last ten ticks of 317 of 384 single-target trials.

Both versions retained the required conversation scores. Both still
reached 64/128 all-eight on each familiar and group-1 long test, with
some clear losses. The circuit's group-1 counts fell from 70/73/97
to 70/70/75. The GRU's fell from 106/83/118 to 76/65/83. The primary
visual reply score and the circuit's corrected-colour and isolated
quiet results beat my predictions. I overestimated the GRU's pointing.

Each joined network starts from L1R and keeps its original parameters
frozen. We added about 266,000 trainable numbers, including a new
feedback population that gets the language context and a sum of word
embeddings. A shared competition over pixels turns word-dependent colour
sensitivity into an activity centre. Offset receptors, several gains,
message boundaries and two clock rates are designed in. The centre,
pixel colours and a learned drive enter movement or speech. A separate
motor-only comparison sees the same single-target and blank screens.
Training supplied ordinary replies, stay/go and velocity. No one labelled
the desired position, attention, colour class, memory slots or actions
inside the network. The simulator owns the display and hand position.
All learned state stays in one model. The screens are simple bright
disks on black, no clutter, clicking or OS control.

[Registered test](round2/pass_marks_J1.txt) · [Full counts and predictions](round2/results/J1/digest.txt) · [Model](round2/joint.py)

## What changed with longer practice (L1R)

The circuit answered all eight final questions correctly in **295 of
384** familiar 30-turn sessions. The first attempt managed **3 of 384**.
When the questions used a new set of wordings, the revised circuit got
**240 of 384** complete sessions right. The GRU did better on both.
The long-session target was 64 of 128 on *each* seed.

| Measure | Circuit, seeds 1 / 2 / 3 | GRU, seeds 1 / 2 / 3 |
|---|---|---|
| Familiar, all eight of eight per 128 | 109 / 79 / 107 | 118 / 122 / 119 |
| New questions, all eight per 128 | 70 / 73 / 97 | 106 / 83 / 118 |
| New questions, eight verbatim per 128 | 60 / 65 / 96 | 91 / 82 / 118 |
| New statements and questions, all eight per 128 | 12 / 28 / 35 | 41 / 48 / 86 |
| Original unseen questions from L1, all eight per 128 | 33 / 65 / 66 | 59 / 45 / 80 |
| New follow-ups, subject mentioned | 77.8 / 78.2 / 75.6% | 52.1 / 72.6 / 80.3% |
| Change in earlier follow-up score | −3.85 / +2.14 / +0.43 points | +8.97 / +1.28 / −0.43 points |

Both models passed short recall, correction, preservation of a second
fact, and declining an untold fact. Zeroing only the plastic memory
reduced immediate recall to zero for both. Both passed on the primary
new questions, contrary to my prediction. A correct mention can hide
a bad reply. Requiring eight exact sentences costs the first circuit
seed ten of its 70 sessions. The earlier reserved questions, repeated
as a secondary check, still trip up both models.

**The full conversation requirement remains open.** The circuit lost
3.85 points in earlier follow-ups on seed one, beyond the three allowed.
I predicted the reverse for the two models. Both passed the smaller
held-text loss check. Neither passed when we rephrased statements as
well as questions on all seeds. Those answers expose a remaining weakness
in how the model understands what a person tells it.

We kept the same six ordinary-conversation checkpoints, the same model,
the same amount of practice and the same tests. In the one revision we
practised 24 turns at a time, more varied phrasing, common words as
values, ordinary interruptions and up to eight facts. We reduced the
learning rate on the speaking layers and changed the amount of word
masking on mixed examples. The experiment cannot separate these effects.
The new reserved questions were set aside before L1. They are unseen
by the models, with the same eight topics.

[Revision plan](round2/pass_marks_L1R.txt) · [Full L1R scores and predictions](round2/results/L1R/digest.txt)

## Two nights with only the weights saved (N1)

**The circuit recalled 190 of 192 answers after a cold restart.** The
GRU recalled 191. Each model had to extract the facts from the user's
side of a conversation. No answer key or replay of the owner's statements
was supplied during sleep. Without any overnight learning, cold recall
was zero for both.

| Counts by seed | Circuit | GRU |
|---|---|---|
| First morning, 64 familiar questions | 64 / 62 / 64 | 63 / 64 / 64 |
| Same questions with live plastic memory kept | 64 / 62 / 64 | 62 / 63 / 64 |
| Corrected facts, 24 questions | 24 / 24 / 24 | 23 / 24 / 24 |
| First morning, 128 new wordings | 103 / 115 / 121 | 108 / 110 / 128 |
| Second morning, 16 unchanged | 16 / 14 / 16 | 15 / 16 / 16 |
| Second morning, 16 changes | 16 / 16 / 16 | 16 / 16 / 16 |

All thresholds passed for both, including earlier-skill retention after
one night and accepting a new statement in the morning. I had expected
both the new wordings and the second night to fail. The second-night
primary panel uses the same two owners per seed as the original test.
The larger four-owner panel gave the circuit 91/96 unchanged and 96/96
changed, versus 95/96 and 94/96 for the GRU. The questions about the
same owner are related observations, not independent people.

**What carries the knowledge?** Both networks gained 139,392 slow
connections. At night a fixed list of 40 generic questions elicits the
addresses learned by the model. A least-squares fit teaches the new
connections to supply what the day's fast memory contributed at those
addresses. Another 128 ordinary questions penalize interference. The
choice of topics and prompts is human guidance. The owner-specific
answers come from the circuit. The next interpreter loads only static
weights, with all voltages and fast matrices at rest. There is no
outside fact table. This is a targeted way to preserve associations.
It did not consistently beat saving the original live plastic memory,
and two simulated nights give little evidence about months of updates.

[Registered test](round2/pass_marks_N1.txt) · [Counts and calibration](round2/results/N1/digest.txt) · [Slow connections](round2/consolidate.py)

## Tracking a ball through swaps (SX)

**A plain feedback circuit learned the cup task.** Practice used 32
events at a time. We tested 200 new streams of 256 events and a
separate 200 streams of 2,048 events. A swap names two of three cups,
or the input is one of two unrelated symbols. The model must report
where the ball is after every event. It starts under the first cup.
It never sees the answer as input.

| Three seeds for each model | Last half of 256 | With feedback cut | Perfect 2,048-event streams per seed |
|---|---|---|---|
| One recurrent conductance population (D) | 100% | 34.07% | 200 / 200 |
| Same principle with extra switches (S) | 100% | 34.07% | 200 / 200 |
| Matched GRU (G) | 100% | 34.07% | 200 / 200 |

Claude's [CS1 benchmark](https://github.com/Bosonoo/hybrid-circuit-ai/blob/claude-v1-hand/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_state/digest.txt)
found the earlier small loop near chance here. We checked the inputs
and answer keys against its generator. D feeds back the previous voltages
of 154 cells in one population. The older design returned a much smaller
part of a layered circuit. Several things changed together, so we cannot
attribute the improvement to width alone. The loop cut kept the passive
charge in D and S and removed signals returning to the gates. For the
GRU the cut removed the previous recurrent state.

There is no memory bank, answer feedback, assigned cup, language decoder
or outside state in this test. The design supplies one-hot event wires,
a learned input projection, the charge equation and a linear readout.
Training supplies the answer after each event. All three networks used
roughly 87,000 learned numbers. The extra switches mattered to S when
we disabled them, yet D did just as well from scratch. My predictions
that D would fail and S would lead were wrong. This is a separate
small circuit. The conversational model has not learned this game here.

[Pass marks](round2/pass_marks_SX.txt) · [Full results](round2/results/SX/digest.txt) · [Code](round2/switches.py)

## Learning from replies alone (L1)

After the first round the strongest memory result relied on eight fields
labelled by topic and explicit instructions about when to write, read and
spell. The new circuit has **none of those labels or assignments**. It
still has built-in machinery for remembering and spelling. The comparison
GRU gets the same machinery. They start from scratch and practise the same
messages in the same order, including the same random input masking.

Each column gives the three seeds in order. Each short condition has
512 examples per seed. Percentages are rounded for display.

| Task | Circuit | GRU | Mark for every seed |
|---|---|---|---|
| A held word after two exchanges | 97.3 / 93.2 / 95.9 | 94.7 / 98.6 / 94.5 | 85% |
| An invented word after two exchanges | 99.2 / 98.6 / 99.8 | 99.6 / 99.6 / 100 | 60% |
| Use a correction | 98.2 / 99.6 / 98.8 | 96.9 / 100 / 98.4 | 90% |
| Mention the superseded word | 0 / 0 / 0 | 0 / 0 / 0 | At most 5% |
| Preserve a second fact | 98.8 / 99.6 / 98.2 | 93.6 / 99.8 / 96.1 | 90% |
| Decline an untold fact | 99.4 / 94.3 / 96.1 | 100 / 98.0 / 99.8 | 80% |
| Name the subject in a follow-up | 80.3 / 79.1 / 77.4 | 54.3 / 67.9 / 78.6 | 50% and three times control |
| Familiar questions, all eight right out of 128 | 3 / 0 / 0 | 7 / 10 / 20 | 64 |
| Unseen questions, all eight right out of 128 | 0 / 0 / 0 | 0 / 0 / 2 | 64 |

When the plastic memory alone was erased, both fell to zero immediate
recall. Saving and loading the full state recovered the same aggregate
scores. These are live-memory tests. The weights-only restart is separate.

Both passed the short marks at all delays up to two turns. Of the D3
values held out of fact practice, 28 also occur in the older text.
On the subset absent there too, after two turns the circuit scored
98.9 / 98.5 / 99.4% and the GRU 100 / 99.4 / 100%. The invented test
words were absent from both kinds of practice.

### Why the long test failed (LX)

Six facts go in. Two get corrected. After 12 further ordinary exchanges
the user asks about all eight topics, including two never mentioned.
The usual score requires the right word, no superseded word and a refusal
where appropriate. We also report exact whole sentences.

We recorded the address the network itself had used for each statement.
After the gap **84.8 / 52.6 / 67.4%** of the words could still be read at
those addresses for the circuit and **93.0 / 91.4 / 97.9%** for the GRU.
Under unfamiliar questions the model's own read returned the right letters
only **44.7 / 17.8 / 34.4%** and **63.5 / 51.3 / 75.8%**, respectively.
Those figures expose two problems. Chatter interferes with storage, and
the query often fails to recover what is still there. A failed read at one
address cannot prove that a word has disappeared everywhere.

Forcing the model to stop writing while being questioned helped some
runs. Neither model gained the required ten points consistently. This
intervention knew when questions started. It is only a diagnostic.
I was too optimistic about retention, the write intervention, and both
models passing the familiar long test. I also expected a higher average
follow-up score for the GRU. The circuit led on average, with no consistent
advantage under the joint test.

### What this counts as

A follow-up hit means the reply mentioned the right subject. Giving the
previous question a different subject reduced this to zero for both models
on all seeds. The test does not measure truth or conversational quality.
On a held-out question about whether an ant makes a good pet, circuit seed
one replied “No, a good pet is a good pet.” High scores leave room for
nonsense. The circuit stayed within three points on both earlier naming
scores, while GRU seed two lost 3.42 points on follow-ups. Both missed the
separate loss limit of 0.05 bits per character on the 540 eligible answers
among 1,210 held records. The old full character-level test remains open.

This is a new event-driven conductance model. It takes a complete message
of at most 16 tokens. Its reply comes out a word at a time. It holds the
message state between inputs. It has a learned lexicon, local windows,
position wires, competitive word selection, two generic plastic matrices,
literal spelling lanes and a fixed punctuation convention. Memory control
and output use learned projections. There is no outside conversation
history or second answering model. The timing differs from round one.
The old scores cannot isolate what changed. The tests are templated
and the unseen forms were written by the experimenter.

[Training and model design](round2/protocol_L1.md) · [Scores](round2/results/L1/digest.txt) · [Diagnostic](round2/results/LX/digest.txt) · [Log](LOG.md)

---

# What one circuit remembered

14 December 2026 · Three training seeds · Existing small models

**Keep the circuit at this size for now.** It can store a corrected word
inside its own state. It cannot yet be trusted to use that word in a longer
conversation. The most useful next work is getting a question to select
the right word and getting the reply to say it. The tests below separate
those two failures.

The revision used the correction in 1,532 of 1,536 short tests. It got
all eight questions right in only 138 of 384 longer conversations. The
separate cold-start test gave the original circuit the right answers
to practise. It recalled 101 of 192 the next morning.

[Try the local window](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_chat/README.md)
· [Experiment log](LOG.md)
· [Architecture review written before training](REVIEW.md)

## What changed

The starting model is the four-layer M3 v2c circuit. It has 2,106,118
parameters and its own memory. No external text notebook, other language
model or lookup supplies answers. I tested both the original fixed list of
practice values and a version which makes up new values 70% of the time.
Each started from the same earlier 12-turn model for that seed. Below,
**original** means the circuit after that fresh practice.

The original missed the live memory targets, triggering the one registered
revision, **R1**. I froze the circuit and added a learned read and write
switch, eight fields and a signal which can spell a stored word. A repeated
write replaces the previous word in that field. Everything that survives a
turn is in the same model state. R1 has 2,138,032 learned parameters plus
fixed and fitted buffers. It still generates its own replies character by
character.

There are important limits. Each field has a preassigned purpose, such as
a dog or a town. It holds one alphabetic word up to 16 letters. Training
labels explicitly mark when to write, which field to select and when to
start spelling. The model gets speaker labels, word boundaries, letter
codes and a learned bias for starting an answer. This is more structure
and supervision than the original received. The result supports this
particular design for eight words. It does not establish that free-form
language alone taught the circuit to store arbitrary facts.

A similar-sized GRU, called **H**, was run separately as a yardstick. It
has its original 256-note memory. Its revised version received the same
kind of additional switch and word storage. H never participates in the
circuit's answers.

## One fact at a time

Each row below has 512 cases per seed. Percentages count the expected
word anywhere in a reply, except for the unknown question, which checks
for an explicit refusal to guess. The test values were held out of the practice
pools. Different test rows draw separate samples.

| Test | Target | Original 1 / 2 / 3 | R1 1 / 2 / 3 |
|---|---:|---:|---:|
| Asked immediately | ≥85% | 39.84 / 49.02 / 34.18 | 99.80 / 99.61 / 99.61 |
| After one other turn | ≥85% | 17.58 / 22.46 / 10.94 | 99.61 / 99.61 / 99.61 |
| After two other turns | ≥85% | 3.71 / 7.23 / 2.93 | 99.22 / 98.44 / 98.83 |
| After twelve other turns | Report only | 0 / 0 / 0 | 95.70 / 92.58 / 97.27 |
| Used the correction | ≥90% | 33.40 / 45.12 / 25.98 | 99.61 / 100 / 99.61 |
| Repeated the old word | ≤5% | 0.59 / 0.78 / 1.56 | 0 / 0 / 0 |
| Kept the other fact | ≥90% | 2.54 / 3.32 / 5.27 | 98.24 / 98.24 / 99.22 |
| Said “I don't know” | ≥80% | 10.94 / 5.08 / 4.88 | 97.07 / 97.27 / 99.02 |

R1 also passed the invented-word marks and the limit on making up an
answer. Two of the 1,536 unknown replies still mentioned the word supplied
for a different field. Clearing all state took R1 recall to zero. Clearing
only transient state kept recall at 99.80–100%. A memory reset still keeps live tensors. Closing the app discards them.

Fresh practice helped. Across zero, one and two intervening turns, the
original's averages were 20.38%, 26.24% and 16.02%. With a fixed practice
list the same seeds scored 4.36%, 4.56% and 2.02%. Both M and H gained at
least 10 points on every seed.

**The old conversation test still failed.** Before R1, seed 2 had
already dropped from 76.92% to 70.09% on naming a subject from rest.
After R1, that seed's follow-up score dropped from 50.43% to 46.58%
against fresh practice. The permitted drop was three points. The revised
H control also missed that limit on seed 2. A pass required all three
seeds. No scaling or further model revision followed.

[CF1 results](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_native_facts/digest.txt)
· [R1 results](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_hold_revision/digest.txt)

## Two ways the same stored word can fail

### A different way of asking

For each held-out tell I compared the familiar question with one new
phrasing for that field. The full expected sentence appeared **1,526 of
1,536 times** on the familiar form and **545 of 1,536 times** on the new
form. Even counting the word alone gave only 591 on the new form.

For example, **“What is my dog's name?”** selected the dog field in all
191 such cases. **“What's my dog's name again?”** selected it in none.
The word was still there. The model produced the expected sentence anyway
in 85 of those 191 rephrased cases.

The program inspected the frozen model just before it answered. All 1,536
words were intact on both forms. On the new wording the read switch opened
correctly 193 times, all for the best-friend question. It stayed closed on
the other 1,343. It never chose a different field. Of 991 inexact replies,
980 had the word but no read. The model still gave
363 exact replies without using the new read switch.

Removing the shared layer's contribution to this one decision left familiar
field selection at 1,536 of 1,536. Removing recent character traces reduced
it to zero. I measured those alternative decisions without sending them back
into the model. This evidence points to reliance on local wording. It does
not tell us that the main circuit can be removed from the rest of the task.

[CF4 counts and method](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_route_probe/README.md)
· [Read decisions](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_route_probe/digest.txt)

### A longer conversation

Each synthetic session gave six distinct facts, corrected two of them,
added twelve unrelated questions and asked about eight fields in shuffled
order. Two fields had never been supplied. The model heard its own replies
and never received a teacher answer. There were 128 sessions per seed.
To pass a session, it had to name all six current values, avoid the two
stale values and decline both unknowns.

| Outcome | Original | R1 | H original | H with R1 |
|---|---:|---:|---:|---:|
| Known values named out of 2,304 | 1 | 1,962 | 0 | 2,257 |
| Corrections used out of 768 | 0 | 657 | 0 | 746 |
| Unknowns declined out of 768 | 340 | 760 | 605 | 768 |
| All eight right out of 384 | 0 | 138 | 0 | 341 |
| All eight sentences exact out of 384 | 0 | 64 | 0 | 21 |

M had a simulated minute before the final questions and H had one second.
Only the within-model comparison holds that gap constant. R1's all-eight
counts were 41, 52 and 45 out of 128. Each missed the required 64.
Getting the word right and matching an entire sentence are different tests.

The longer sessions used practised question forms. **All 2,304 latest
words were intact and selected correctly.** In all 342 misses, the signal
to spell that word never fired during the answer. Best friend accounted
for 115 misses and town for 92. H showed the same failure on its 47 misses.
Those observations locate the problem. They do not guarantee that forcing
the signal would produce a good sentence.

In the separate ordinary conversation check, both models got a simulated
minute. R1 named the subject 68.68%, 69.06% and 64.53% of the time after
silence, within five points of no gap. H dropped to 31.32%, 49.81% and
47.55%. R1 stayed over 60% for subject naming in the fifth round of a
60-question stream. Its ordinary follow-ups still missed the 50% threshold
on two seeds. These are small synthetic language tests. They cannot establish
that the model can sustain an open-ended conversation.

[CF3 conversation results](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_stream_check/digest.txt)
· [CF5 field and spelling checks](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_session_probe/digest.txt)

The two diagnostic runs reproduced their respective scores exactly.
They inspect the same examples and do not add independent trials.

## What survived closing and starting again

This separate test used the original fresh models, **without R1**.
Four simulated profiles per seed each supplied eight facts and three
corrections. I trained on labelled examples of the latest answers for
300 updates, then asked the questions with empty state. This tests what
was learned in the weights. It bypasses the problem of deciding which
parts of a conversation to learn.

| First morning | Circuit | H control |
|---|---:|---:|
| Latest value on practised wording | 101 / 192 | 192 / 192 |
| Latest value on a new wording | 32 / 96 | 63 / 96 |
| Corrected word, practised wording | 37 / 72 | 72 / 72 |
| Obsolete word on those corrections | 0 / 72 | 0 / 72 |

The circuit scored 50.0%, 62.5% and 45.3% on the practised forms, below
the 80% target on every seed. For the first profile only, the separate
100-, 300- and 600-update tests got 9, 18 and 25 of 48 familiar answers
respectively. Longer practice helped that profile but remained well
short of the target.

On the second night, two profiles per seed returned with four changes
each. I took the same first-night weights twice and spent the same
number of updates rehearsing either just the changes or all eight current
values. The rows count correct answers across the three seeds.

| Second morning | Unchanged, out of 48 | Changed, out of 48 |
|---|---:|---:|
| Circuit, practise changes | 0 | 33 |
| Circuit, practise all eight | 26 | 19 |
| H, practise changes | 13 | 48 |
| H, practise all eight | 48 | 48 |

Replaying everything retained more unchanged answers in the circuit but
reduced correct answers about the changes. Neither schedule met the
combined target of 70% unchanged and 80% changed on each seed. The circuit
also lost more ordinary conversation skill than allowed on seed 1. Its
immediate use of new facts stayed within the permitted ten-point drop.
I expected better cold-start recall and worse immediate retention.
The control also missed two old-skill checks despite its high overnight scores.

[CF2 results](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_native_sleep/digest.txt)
· [Practice and scoring method](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_native_sleep/README.md)

## What I would do next

1. **Teach the question switch to use more than the recent characters.**
   Train on varied wording, including corrections and questions that sound
   alike but refer to different fields. Keep entire families of questions
   unseen until evaluation. Test the read decision again with each source
   of information removed. The present eight rephrasings are now known
   diagnostics and should not be used as a new blind test.
2. **Practise speaking from the model's own replies.** At training time,
   let the circuit generate the lead-in to a value and teach it to start
   spelling at the appropriate point in that lead-in. Include examples
   where the correct response is to decline. Replay ordinary conversation
   and require the same old-skill limit on every seed. Score both full sentences
   and word mentions.
3. **Keep one state when linking words to motion.** Use the existing
   proposed stroke inputs for both visible and requested shapes. See the
   [pre-run review](REVIEW.md) for how to interrupt the hand with a new
   instruction, test a correction after motion and check that speech
   actually controls the hand. This session did not combine them.

These are proposals. The single registered model change has been used.
The larger language model, long-term owner memory, free-form instructions,
screen perception and drawing remain unproven by this work.

## Checking the evidence

Each experiment has its own timestamped `pass_marks_cg_*.txt`, script,
per-seed results and digest in
[`lane_bench`](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench).
All decisions use the unrounded percentages reconstructed from counts.
The diagnostic breakdowns were registered **after** seeing the corresponding
headline scores, before measuring the internal states. The [log](LOG.md)
lists predictions that were wrong as well as passes and misses.

From that directory, `python -I -B cg_verify_results.py` checks the public
aggregate evidence with the standard library. It verifies the training
logs, paired starts, counts, owner averages, read and spelling diagnostics
and the viewer tests. This is an integrity check. Rerunning training also
requires the existing external corpus and the six original checkpoints.

The 42 retrieved checkpoints stay outside Git in
`~/Documents/data/chatgpt-v1/`. There are twelve CF1 models, six R1 models
and 24 first-night models. The day-two and learning-duration comparisons
retain scores only. `python -I -B cg_verify_archive.py` checks these local
files. It can also take `--root` pointing to their folder. All 95 base
tensors in each revised circuit and all 12 in each revised control match
the corresponding freshly trained model exactly. The [archive summary](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_archive/summary.json)
contains counts only.

Publication is limited to the `chatgpt-v1` branch, based on
`checkpoint-2026-12-14` at `fa50b63`. I also reviewed `main` at
`8d5468f`. No branch merge, additional corpus or desktop recordings
were needed.

## Compute and cost

One four-GPU A100 rental ran from 07:26 to 09:26 UTC. The provider's
instance charges totalled **USD 8.708** of the USD 200 limit, comprising
USD 8.621 for compute, USD 0.068 for disk and USD 0.019 for transfers.
All experiments shared this one bill. The local checks had no rental
cost. After checking the files I destroyed the rented instance, confirmed
it was gone and cleared the temporary access key and staging copies.
