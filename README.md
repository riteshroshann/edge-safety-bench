# edge-safety-bench

A test of whether a model that passes a safety check on a server also passes on the edge device it ships to.

## The question

The weights may be the same, but the number format, the runtime and the chip are not. Teams often report the server result. "No significant difference" is weak evidence that it carries over, because a small test finds no difference either.

The plan is to measure how much results move between identical runs, then test for equivalence against a margin fixed in advance.

## Status

No code yet. No results yet. The order of work is: read the closest prior work and write PRIOR.md, commit a preregistration (PREREG.md), then write code and tests. What is new here, if anything, is left open until PRIOR.md supports it.

Built with help from AI coding tools.

Engineered by Ritesh Roshan. MIT licence.
