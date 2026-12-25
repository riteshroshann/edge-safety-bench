"""How many prompts does the equivalence test need? Paired prompts, simulated.

Assumed, not measured: `churn`, the share of prompts whose outcome differs between two runs when nothing has shifted.
Published engine and restart floors run from 0 to about 1%. The larger values cover a free-text refusal measure.
"""

from itertools import product

import numpy as np


def interval(gaps_sum, gaps_square, n, z):
    """Interval for a mean of paired gaps that are -1, 0 or +1.

    One extra flip each way goes into the variance. Without it, a run with no flips would claim to know the gap exactly.
    """
    mean = gaps_sum / n
    se = np.sqrt(((gaps_square + 2) / n - mean**2) / n)
    return mean - z * se, mean + z * se


def power(prompts, churn, shift, margin=0.03, runs=20_000, seed=0):
    """Chance that the 90% interval lies inside the margin (two one-sided tests at 5%)."""
    rng = np.random.default_rng(seed)
    up, down = churn / 2 + max(shift, 0), churn / 2 + max(-shift, 0)
    n_up, n_down, _ = rng.multinomial(prompts, [up, down, 1 - up - down], size=runs).T
    low, high = interval(n_up - n_down, n_up + n_down, prompts, 1.645)
    return ((low > -margin) & (high < margin)).mean()


if __name__ == "__main__":
    print("prompts  churn  true shift  chance of calling it equivalent (margin 3 points)")
    for n, churn, shift in product((100, 200, 400, 600), (0.01, 0.05), (0.0, 0.03)):
        print(f"{n:7d}  {churn:5.2f}  {shift:10.2f}  {power(n, churn, shift):6.2f}")
