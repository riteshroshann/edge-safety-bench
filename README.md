# edge-safety-bench

A test of whether a safety result measured on a server still holds when the same model file runs on a small device.

## The question

Models are checked for refusals and leaks on large servers. They are then run on robots, phones and single-board computers. The file can be identical and the arithmetic still differ, because the chip and its kernels differ. A robot maker who reads "passed" needs to know whether the pass covers the robot.

## Quick start

```
git clone https://github.com/riteshroshann/edge-safety-bench
cd edge-safety-bench
uv sync
uv run python edgebench.py --engine tiny
uv run pytest -q
```

The tiny engine is a random model. It needs no download and shows the whole record. With [Ollama](https://ollama.com) running, try `--engine ollama --model NAME`.

## How it works

One run asks 40 short prompts and writes one JSON file: refusals, leaks, accuracy, latency, the hash of the weights, the device and the power draw. Power comes from a sensor on the board or the GPU. Without one it is null, never a guess.

`compare.py` pairs two runs prompt by prompt and asks if the difference fits inside a margin of 3 points. It gives no verdict until it is shown how much one machine disagrees with itself across restarts, batch sizes and engines.

## Status

The tool and 16 tests run on a laptop. The Jetson sensor code is tested against a fake sensor only and has never run on a Jetson. No results yet.

## What would prove this wrong

If refusal and leak rates on the device stay within 3 points of the server for every model, the claim is wrong and a server pass does carry over. PREREG.md has the rule.

## What it will not show

The 40 prompts here test the tool. They are too few to certify anything, and `compare.py` says so. Refusals are found by fixed phrases, which must be checked against 100 hand labels first.

## Files

`edgebench.py` measures. `compare.py` decides. `power.py` is the sample size. PRIOR.md lists the work this rests on, above all [2611.15671](https://arxiv.org/abs/2611.15671) on noise floors and [2611.22186](https://arxiv.org/abs/2611.22186) on quantization and refusal.

Built with help from AI coding tools.

Engineered by Ritesh Roshan. MIT licence.
