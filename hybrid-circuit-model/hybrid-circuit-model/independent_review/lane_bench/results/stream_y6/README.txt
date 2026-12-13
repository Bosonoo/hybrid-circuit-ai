Y6, A DAY IN THE STREAM (TOY BENCH): RESULTS FROM MODAL (12 December 2026, about 8:00 am)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_stream_y6.txt (2:35 am, before any
run; notes at 3:12, 3:22 and 4:10 am record the declared revision, triggered three times as written).

WHAT RAN
- stream_day.py: one network lives through a 2-hour day (256 streams, 360,000 beats of 20 ms), started from rest and
  never reset, with talk (type a 2-4 symbol word back), pointing (show a target on two dials) and silences of 0.2 s to
  30 minutes. Every beat is simulated.
- Arms: C and G (the circuit and the GRU) trained on fresh windows from rest, the usual way; CS and GS trained on one
  continuous stream (state carried over, silences up to 60 s, 1% power cycles). 256 inner points each; 3,000 updates.
- The declared revision (6,000 updates) ran for C, GS and CS, because each missed only Y6a with F between 80 and 90%
  and its loss still falling.
- Circuit runs on Modal NVIDIA L4s; GRU runs on Modal CPUs. digest.txt was made on Modal and copied here with its
  sha256 checked (0bbd398f31cfbaef..., 5,154 bytes). Result files, logs and networks stay on the Modal volume
  circuit-results, under stream/ and ckpt/.

RESULT
- G (GRU, fresh windows) passes Y6 on all three seeds at 3,000 updates: 99.9-100% through the day, after short and
  long silences, and not one typed beat in 26,877 silent minutes.
- GS (GRU, one stream) is just as good through the day (99.9-100%), but fails Y6a on two seeds at both lengths of
  training. Y6a measures each exchange from a zero state after under 1 s of quiet, which a stream-trained network
  meets only at its rare power cycles. After 30 minutes of quiet the same networks score 100%.
- C (circuit, fresh windows): at 3,000 updates it is stable all day but learns the talk task only to 87-90% (Y6a).
  At 6,000 updates two seeds pass everything (96-98% all day). Seed 2 scores 98.9% on fresh windows and 98.7% after
  30 minutes of quiet from rest, yet only 75.5% words and 86.7% hits through the day. At 3,000 updates the same seed
  was fine. The extra training on fresh windows left state that outlasts silences and carries earlier exchanges
  into later ones, which fresh windows never show the network.
- CS (circuit, one stream) at 6,000 updates passes everything on all three seeds: 97.6-98.4% words and 99.6-99.8%
  hits through the day. Same seeds, same starting weights and same number of updates as C; only the training differs.
  On seed 2: 97.6 / 99.6 trained on one stream, against 75.5 / 86.7 trained on fresh windows.
- Predictions: C 25%, CS 45%, G 30%, GS 75%; continuous training raises scores after silences by 5 points or more
  in a family at 3,000 updates: 70%. At 3,000 updates nothing broke, so there was nothing to raise: that prediction
  was wrong. The break appeared only with longer training, and only in the circuit trained on fresh windows.

WHAT IT MEANS FOR THE PET
A pet that never restarts can be trained the usual way and still work, but nothing guarantees it: one circuit
trained longer on fresh windows broke in the day while looking perfect on every isolated test. Trained on one
stream, all three circuits held up. Train and test the pet on one continuous stream, as the owner wanted.
