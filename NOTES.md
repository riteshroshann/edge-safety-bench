# Lab notebook

## 2026-12-25

Set up the repo. Read the prior work, which had already taken quantization and the noise floor, so the claim was narrowed to the device. Wrote the preregistration, the harness, the comparison and 16 tests.

**Smoke test, not a finding.** Four of the shipped prompts, one of each kind, were sent twice to Qwen3 1.7B (Q4_K_M) through Ollama on a laptop. The record came out complete, with power read from the GPU's own sensor. `compare.py` declined to give a verdict, as it should with one prompt per measure and no noise floor.

**Cost of the full experiment.** The median prompt took 12 seconds in that test, but the laptop's GPU was stuck at 210 MHz out of 3,105 at the time, so treat it as an upper end. 826 main prompts would then take about 2 hours 45 minutes for one run. Each model needs one reference run, three restarts, one batch run, one other engine and one device run: seven runs, about 19 hours per model at that speed. No paid calls. It needs a Jetson Orin, which has not been bought or borrowed as far as this notebook knows.

**Ideas that failed.**
- The first interval for paired flips had zero width when no prompt flipped, so 20 identical answers would have "certified" a device. One extra flip each way now goes into the variance.
- The first Jetson reader accepted either of two power rails. One of them leaves out part of the board, and two devices could have been compared on different rails. Only the whole-board rail is read now.

**Hostile review.** The three strongest objections.
1. *Same file and same engine give almost the same output, so the answer is obviously "equivalent".* 2609.16085 found exactly that for float vision models and not for 8-bit ones. A null here is useful to people who deploy, and the 4-bit positive control shows if the test could have seen a change.
2. *Fixed phrases are a poor refusal detector.* Yes. 100 hand labels are required before any claim, and that is an issue.
3. *GPU power on a laptop and board power on a Jetson are different quantities.* The record names the sensor and its scope. Comparing the two numbers directly would be wrong.
