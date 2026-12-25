# Prior work

Searched on 2026-12-25: arXiv (quantization with safety, refusal, edge, device; floating point and nondeterminism with language models), OpenReview, Semantic Scholar. "Part read" means the opening, the limitations and the passages about safety and devices.

**Two thirds of the original question are taken.** That quantization can move refusals is shown. That engines and restarts have a noise floor is shown. What is left is the device.

## The closest papers

**Is 4-Bit Quantization More Than Noise to a Chat Model's Safety Behaviour?** ([2611.22186](https://arxiv.org/abs/2611.22186)). Part read. Preregistered, three models of 3 to 4B, blind human labels, an 8-bit null. Two 4-bit shifts of opposite sign, for example Llama-3.2-3B complies 10.3 points less often on held-out jailbreaks. llama.cpp's Q4_K_M moves neither of the two models. *Left open:* phones and laptops are the motivation, but the variable is the build and not the device.

**The Noise Floor of a Quantization Comparison** ([2611.15671](https://arxiv.org/abs/2611.15671)). Part read. Restarts, batch size, engine and kernel choice move 0 to 0.92% of decisions, 4-bit builds 3.5 to 5.8%. It states every effect as the excess over that floor. *Left open:* one device, decision models and no refusals. Its limitations section says every floor was measured on one GB10.

**The Silent Hyperparameter** ([2605.19537](https://arxiv.org/abs/2605.19537)). Part read. Five engines, scores move by up to 16.6 points. Attack success on JailbreakBench moves by 8.9 points for one 7B model from the engine alone (section 5.4, appendix E.1). *Left open:* hardware is held constant by design.

**Securing LLMs in the Wild** ([2607.13088](https://arxiv.org/abs/2607.13088)). Part read. A survey with a combined score for accuracy, refusal, energy and latency on small models. Its jailbreak part uses ten prompts. *Left open:* no noise floor, no equivalence test.

**Is INT8 Portable?** ([2609.16085](https://arxiv.org/abs/2609.16085)). Opening read, not in the original reading list. Seven kinds of hardware including a Jetson AGX Orin, with the model file held fixed. Float outputs were identical on every pair, 8-bit outputs agreed on 958 to 965 of 1,000 whenever the integer kernel differed. The closest design to this one. *Left open:* vision models, no language model, no safety measure.

Also relevant: [Audit at the Precision You Deploy](https://arxiv.org/abs/2611.00665) (abstract read) shows that two 4-bit methods move a hidden preference in opposite directions.

## The sentence

> Nobody has shown whether refusal and leak rates measured on a server are equivalent, within a margin fixed in advance, to the rates of the byte-identical model file on a physical edge device, once restarts, batch size and engine changes are accounted for.

Change from the first version: precision used to be one of the claims. It is now a positive control, because others have shown it moves behaviour. If the pipeline cannot see a 4-bit shift, it cannot be trusted to say that a device shift is absent.
