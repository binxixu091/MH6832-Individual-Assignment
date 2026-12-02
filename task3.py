# %% [markdown]
# ## Task 3: First-visit Monte Carlo control 

# %% [markdown]
# ### Shared market and Bellman model

# %%
from itertools import product
from pathlib import Path
from math import exp
import numpy as np

# %%
Lower = 10
Upper = 22
Start_wealth = 12
Wealth_grid = np.arange(Lower, Upper)
Start_index = Start_wealth - Lower
Alpha = 0.08
Gamma = 0.90
Up_probabilities = np.arange(35, 81, 5) / 100
Up_return_percent = 20
Down_return_percent = -10
Portfolio_names = np.array(["A", "B", "C"])
Portfolios = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 5, 5],
    [0, 0, 0, 0, 0, 0, 0, 18, 0, 0],
])
Feasible = Wealth_grid[:, None] >= Portfolios.sum(axis=1)

# %%
def build_market_model():
    """Return expected rewards R[x, a] and live-state probabilities P[x, a, x']."""
    up = np.array(list(product((False, True), repeat=Up_probabilities.size)))
    outcome_probabilities = np.where(up, Up_probabilities, 1 - Up_probabilities)
    outcome_probabilities = outcome_probabilities.prod(axis=1)

    returns_percent = np.where(up, Up_return_percent, Down_return_percent)
    profit_cents = Portfolios @ returns_percent.T
    raw_wealth_cents = 100 * Wealth_grid[:, None, None] + profit_cents[None, :, :]

    utilities = 1 - np.exp(-Alpha * raw_wealth_cents / 100)
    rewards = utilities @ outcome_probabilities

    next_wealth = raw_wealth_cents // 100
    transitions = np.stack(
        [(next_wealth == wealth) @ outcome_probabilities for wealth in Wealth_grid],
        axis=-1,
    )
    return rewards, transitions

# %%
def action_values(rewards, transitions, values):
    """Apply one Bellman backup for every feasible state-action pair."""
    expected_values = rewards + Gamma * (transitions @ values)
    return np.where(Feasible, expected_values, -np.inf)

# %% [markdown]
# ### Exact policy evaluation and benchmark

# %%
Evaluation_tolerance = 1e-12
Tie_tolerance = 1e-12

# %%
def evaluate_policy(policy_rewards, policy_transitions):
    """Solve the Bellman system for a fixed policy, including stochastic policies."""
    matrix = np.eye(Wealth_grid.size) - Gamma * policy_transitions
    values = np.linalg.solve(matrix, policy_rewards)
    residual = np.max(np.abs(matrix @ values - policy_rewards))
    if residual > Evaluation_tolerance:
        raise ArithmeticError(f"Policy evaluation residual is too large: {residual}")
    return values, residual

# %%
def policy_iteration(rewards, transitions):
    states = np.arange(Wealth_grid.size)
    policy = np.zeros(Wealth_grid.size, dtype=int)  # Portfolio A is feasible everywhere.
    policies = []
    history = []
    max_residual = 0.0

    while True:
        values, residual = evaluate_policy(rewards[states, policy], transitions[states, policy])
        max_residual = max(max_residual, residual)
        policies.append(policy)
        history.append(values[Start_index])

        q_values = action_values(rewards, transitions, values)
        best_actions = q_values.argmax(axis=1)
        improvement = q_values[states, best_actions] - q_values[states, policy]
        improved_policy = np.where(improvement > Tie_tolerance, best_actions, policy)
        if np.array_equal(improved_policy, policy):
            return values, np.array(policies), np.array(history), max_residual
        policy = improved_policy

# %% [markdown]
# ### First-visit Monte Carlo control

# %%
##Task 3: first-visit Monte Carlo control
Checkpoints = (100, 500, 1_000, 2_500, 5_000, 10_000, 20_000, 30_000)
Pilot_episodes = 2_000
Test_episodes = 20_000
# Each run lists its label, epsilon, pilot seed, and training seed.
# Epsilon None denotes exploring starts.
Runs = (
    ("Exploring starts", None, 1001, 2001),
    ("Epsilon = 0.05", 0.05, 1002, 2002),
    ("Epsilon = 0.20", 0.20, 1003, 2003),
)
Test_seeds = (3001, 3002)
Feasible_actions = tuple(tuple(np.flatnonzero(row)) for row in Feasible)
Feasible_pairs = tuple(map(tuple, np.argwhere(Feasible)))
Low_exit = -1
High_exit = Wealth_grid.size

# %%
def simulate_episode(greedy, epsilon, rng, exploring_start=False):
    """Sample independent stock returns until the first exit."""
    state = Start_index
    first_action = None
    if exploring_start:
        state, first_action = Feasible_pairs[rng.integers(len(Feasible_pairs))]
    episode = []

    while True:
        if first_action is not None:
            action = first_action
            first_action = None
        elif epsilon and rng.random() < epsilon:
            actions = Feasible_actions[state]
            action = actions[rng.integers(len(actions))]
        else:
            action = greedy[state]

        up = rng.random(Up_probabilities.size) < Up_probabilities
        returns_percent = np.where(up, Up_return_percent, Down_return_percent)
        profit_cents = int(Portfolios[action] @ returns_percent)
        raw_cents = 100 * (Lower + state) + profit_cents
        reward = 1 - exp(-Alpha * raw_cents / 100)
        episode.append((state, action, reward))
        if raw_cents < 100 * Lower:
            return episode, Low_exit
        if raw_cents >= 100 * Upper:
            return episode, High_exit
        state = raw_cents // 100 - Lower

# %%
def first_visit_update(episode, estimates, counts, greedy):
    first_returns = {}
    discounted_return = 0.0
    for state, action, reward in reversed(episode):
        discounted_return = reward + Gamma * discounted_return
        first_returns[state, action] = discounted_return

    visited_states = set()
    for pair, discounted_return in first_returns.items():
        counts[pair] += 1
        estimates[pair] += (discounted_return - estimates[pair]) / counts[pair]
        visited_states.add(pair[0])

    for state in visited_states:
        actions = Feasible_actions[state]
        position = estimates[state, list(actions)].argmax()
        greedy[state] = actions[position]

# %%
def train(epsilon, seed):
    rng = np.random.default_rng(seed)
    estimates = np.zeros(Feasible.shape)
    counts = np.zeros(Feasible.shape, dtype=int)
    greedy = np.zeros(Wealth_grid.size, dtype=int)
    snapshots = []
    for number in range(1, Checkpoints[-1] + 1):
        episode, _ = simulate_episode(greedy, epsilon, rng, exploring_start=epsilon is None)
        first_visit_update(episode, estimates, counts, greedy)
        if number in Checkpoints:
            snapshots.append(greedy.copy())
    return snapshots

# %%
def policy_weights(greedy, epsilon):
    exploration = 0.0 if epsilon is None else epsilon
    weights = exploration * Feasible / Feasible.sum(axis=1, keepdims=True)
    weights[np.arange(Wealth_grid.size), greedy] += 1 - exploration
    return weights

# %%
def exact_value(greedy, epsilon, rewards, transitions):
    weights = policy_weights(greedy, epsilon)
    policy_rewards = np.sum(weights * rewards, axis=1)
    policy_transitions = np.einsum("sa,san->sn", weights, transitions)
    values, _ = evaluate_policy(policy_rewards, policy_transitions)
    return values[Start_index]

# %%
def sample_outcomes(greedy, epsilon, seed, episodes, exploring_start=False):
    rng = np.random.default_rng(seed)
    lengths = np.empty(episodes, dtype=int)
    lower_exits = 0
    for index in range(episodes):
        episode, exit_side = simulate_episode(greedy, epsilon, rng, exploring_start)
        lengths[index] = len(episode)
        lower_exits += exit_side == Low_exit
    lower_fraction = lower_exits / episodes
    return lower_fraction, 1 - lower_fraction, lengths

# %%
def save_figure(gaps, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, ax = plt.subplots(figsize=(6, 2), layout="constrained")
    styles = (
        ("#174778", "o", "-", "Exploring starts"),
        ("#a65515", "s", "--", r"$\varepsilon=0.05$"),
        ("#297059", "^", "-.", r"$\varepsilon=0.20$"),
    )
    for gap, (color, marker, line, label) in zip(gaps, styles):
        ax.plot(Checkpoints, gap, color=color, marker=marker, linestyle=line,
                label=label, markersize=3.5, linewidth=1.5)
    ax.set(xscale="log", xlabel="Training episodes $n$ (log scale)",
           ylabel=r"$v^*(x_0)-v_{\pi_n}(x_0)$", ylim=(-0.03, 0.73))
    ax.set_xticks(Checkpoints, minor=False)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{x/1000:g}k" if x >= 1000 else f"{x:g}")
    )
    ax.grid(axis="y", color="#e2e8f0")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", ncols=3, fontsize=8, frameon=False)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)

# %%
def main():
    initial = np.zeros(Wealth_grid.size, dtype=int)
    print(f"Pilot ({Pilot_episodes:,} episodes per initial policy)", flush=True)
    for label, epsilon, seed, _ in Runs:
        _, _, lengths = sample_outcomes(
            initial, epsilon, seed, Pilot_episodes, exploring_start=epsilon is None
        )
        print(f"{label}: mean {lengths.mean():.2f}, 95th percentile "
              f"{np.quantile(lengths, 0.95):.0f}, max {lengths.max()} weeks", flush=True)

    rewards, transitions = build_market_model()
    benchmark, _, _, _ = policy_iteration(rewards, transitions)
    print(f"\nTask 2 benchmark at x0: {benchmark[Start_index]:.10f}", flush=True)
    print("Figure 3 data (episodes | greedy portfolio at x0 | exact gap)", flush=True)
    gaps = []
    final_policies = []
    for label, epsilon, _, seed in Runs:
        print(label, flush=True)
        snapshots = train(epsilon, seed)
        final_policies.append(snapshots[-1])
        run_gaps = []
        for number, greedy in zip(Checkpoints, snapshots):
            value = exact_value(greedy, epsilon, rewards, transitions)
            gap = benchmark[Start_index] - value
            if gap < -1e-10:
                raise ArithmeticError("A checkpoint value exceeds the policy-iteration benchmark")
            run_gaps.append(max(0.0, gap))
            print(f"{number:>6} | {Portfolio_names[greedy[Start_index]]} | {run_gaps[-1]:.9f}")
        gaps.append(run_gaps)
        final_actions = " ".join(Portfolio_names[snapshots[-1]])
        print(f"Final greedy portfolios in wealth order: {final_actions}", flush=True)

    print(f"\nTable 2 ({Test_episodes:,} fresh episodes per frozen policy, all from x0)", flush=True)
    print("Policy | Lower exit fraction | Upper exit fraction | Mean weeks", flush=True)
    for index, seed in enumerate(Test_seeds):
        label, epsilon, _, _ = Runs[index]
        lower, upper, lengths = sample_outcomes(final_policies[index], epsilon, seed, Test_episodes)
        print(f"{label} | {lower:.5f} | {upper:.5f} | {lengths.mean():.4f}", flush=True)

    path = Path.cwd() / "exploration_sensitivity.pdf"
    save_figure(gaps, path)
    print(f"Figure 3: {path.name}")


if __name__ == "__main__":
    main()


