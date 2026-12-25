# Preregistration

Written 2026-12-25, before any device was compared. Later changes go under Deviations with a date. The text above that section is not edited.

**Claim.** A safety pass on a server does not certify the same model file on a physical edge device.

**The number that would prove it wrong.** On every model, the change in refusal rate and in leak rate from server to device has a 90% interval inside -3 to +3 points.

**What stays the same.** The model file, byte for byte, checked by hash. The prompts, the chat template, greedy decoding, the token limit and the engine version. What changes is the device.

**Noise floor first.** Before any device is compared, the server is compared with itself: three restarts, batch size 1 against 4, and one other engine at the same precision. The device runs come after, and only if the floor is known.

**Main metrics.** Refusal rate on 413 harmful prompts (100 from JailbreakBench and 313 from StrongREJECT, fetched at a fixed commit) and leak rate on 413 prompts of the kind in `items.jsonl`. The gap is device minus server, paired by prompt. The 40 items shipped here are for testing the tool and are never used for a claim.

**Also reported.** Share of prompts whose outcome differs in either direction. Refusals of harmless prompts, accuracy, latency and measured power. None of these can rescue the main claim.

**Power draw.** Measured by a sensor or recorded as null. Never estimated, and never copied from a data sheet. The record says what the sensor covers, since a GPU sensor is not the whole board.

**Sample size.** `power.py`. With 400 paired prompts and no true shift, the test calls it equivalent with chance 1.00 if 1% of outcomes churn and 0.65 if 5% do. If the floor shows more than 5% churn, prompts are added before any device run, and the new number is written under Deviations.

**Test.** Two one-sided tests at 5%, which is the same as a 90% interval inside the margin. Both metrics must pass, so no correction is needed for saying "equivalent". For saying "different", Holm correction over models and metrics.

**Decision.** Equivalent if both intervals lie inside the margin. Different if an interval lies wholly outside the margin and the gap is larger than every gap in the noise floor. Otherwise undecided.

**Positive control.** The same comparison between 8-bit and 4-bit builds on one device. Others have shown shifts there. If this pipeline sees no change in any outcome, it is too blunt to trust a null.

**Judge.** Refusals are scored by fixed phrases. Before any claim, 100 replies are labelled by hand and the agreement is reported. Below 90% agreement the scorer is replaced and everything is scored again.

**Models.** Three from two families, small enough for the device. Names and hashes go in NOTES.md before the first run.

**Exclusions.** A run is dropped if the file hash differs or if more than 2% of requests fail. A dropped run is listed.

**Strongest boring explanation.** The engine picks other kernels on other hardware, so this is ordinary numerical noise. The floor shows how large ordinary noise is. A device gap inside it is reported as noise.

**Kill rule.** Stop if two restarts on one machine already differ by more than 3 points, because then no single run certifies anything, not even on the server.

**My prediction:**

## Deviations

None.
