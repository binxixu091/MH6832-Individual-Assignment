# MH6832 Assignment 1: Portfolio optimization in a binomial market
The three tasks use the same 10-stock market, wealth grid and portfolio menu. Starting wealth is \$12. Trading ends when raw post-trade wealth falls below \$10 or reaches at least \$22. Each script builds or samples the market from parameters defined in the code.

## Dependencies and Setup
The results were reproduced using Python 3.12, NumPy 2.3.5, and Matplotlib 3.10.8. From the repository root, run these commands to create a virtual environment and install the dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 matplotlib==3.10.8
```

## Task 1: Value Iteration
```bash
python task1.py
```

The script enumerates the 1,024 joint weekly return outcomes and applies synchronous Bellman optimality updates from zero. It stops when the maximum value change across the wealth grid is at most `1e-10`.

It writes **Figure 1** to `value_iteration.pdf`. The expected result is **121 sweeps**, with value **6.7770877319** and greedy portfolio **B** at the starting wealth.


## Task 2: Policy Iteration
```bash
python task2.py
```

Starting with portfolio A at every wealth level, the script alternates direct policy evaluation under the exact market model and greedy policy improvement. The policy evaluation residual check and the tie tolerance both use `1e-12`. The script keeps the current portfolio on a tie and stops once the policy is stable. It reruns value iteration in memory to check agreement across the grid within `1e-8`.

It writes **Figure 2** to `policy_iteration.pdf` and prints **Table 1**. At the starting wealth, the value increases from **6.6141524943** at round 0 to **6.7770877322** at round 1. The final portfolio choices agree with Task 1. The converged value is the benchmark for Task 3.

## Task 3: First-visit Monte Carlo control
```bash
python task3.py
```

The script compares exploring starts and two fixed epsilon-greedy policies. Exploring starts samples uniformly from the 28 feasible state–action pairs. The epsilon-greedy runs start at wealth 12. Each run starts with zero action values, breaks ties in portfolio order A, B, C, and updates each visited pair using its first-visit discounted return.

Each run uses 2,000 pilot episodes and 30,000 training episodes. The eight checkpoints are 100, 500, 1,000, 2,500, 5,000, 10,000, 20,000 and 30,000 episodes. At each checkpoint, the script evaluates the frozen policy under the exact market model, retaining its exploration probabilities. It writes **Figure 3** to `exploration_sensitivity.pdf`.

| Run | Pilot seed | Training seed | Final gap at starting wealth |
| --- | ---: | ---: | ---: |
| Exploring starts | 1001 | 2001 | 0.000000 |
| Epsilon = 0.05 | 1002 | 2002 | 0.105701 |
| Epsilon = 0.20 | 1003 | 2003 | 0.391659 |

For **Table 2**, the script runs 20,000 fresh episodes from wealth 12 under each of the two frozen final policies.

| Final policy | Test seed | Lower exit fraction | Upper exit fraction | Mean weeks |
| --- | ---: | ---: | ---: | ---: |
| Exploring starts | 3001 | 0.00050 | 0.99950 | 32.1675 |
| Epsilon = 0.05 | 3002 | 0.00060 | 0.99940 | 31.0547 |
