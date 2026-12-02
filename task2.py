# %% [markdown]
# ## Task 2: Policy Iteration

# %% [markdown]
# ### Shared market and Bellman model

# %%
from itertools import product
from pathlib import Path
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
Vi_tolerance = 1e-10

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

# %%
def value_iteration(rewards, transitions):
    values = np.zeros(Wealth_grid.size)
    history = [values[Start_index]]
    sweep_change = np.inf

    while sweep_change > Vi_tolerance:
        new_values = action_values(rewards, transitions, values).max(axis=1)
        sweep_change = np.max(np.abs(new_values - values))
        values = new_values
        history.append(values[Start_index])

    greedy = action_values(rewards, transitions, values).argmax(axis=1)
    return values, greedy, np.array(history), sweep_change

# %% [markdown]
# ### Policy Iteration

# %%
Evaluation_tolerance = 1e-12
Tie_tolerance = 1e-12
Agreement_tolerance = 1e-8
Table_wealth = (10, 12, 14, 18)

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

# %%
def save_figure(history, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    fig, ax = plt.subplots(figsize=(6, 2), layout="constrained")
    rounds = np.arange(history.size)
    ax.plot(rounds, history, "o-", color="#174778", linewidth=1.8, markersize=4)
    for round_number, value in zip(rounds, history):
        offset = (0, 6)
        ax.annotate(
            f"{value:.6f}", (round_number, value), xytext=offset,
            textcoords="offset points", ha="center", fontsize=8,
        )
    ax.set(xlabel="Policy round $j$", ylabel=r"$v_{\pi_j}(x_0)$")
    ax.set_xticks(rounds)
    ax.margins(x=0.15, y=0.23)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    ax.grid(axis="y", color="#e2e8f0")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)

# %%
def main():
    rewards, transitions = build_market_model()
    values, policies, history, max_residual = policy_iteration(rewards, transitions)
    vi_values, vi_policy, _, _ = value_iteration(rewards, transitions)
    max_difference = np.max(np.abs(values - vi_values))
    if max_difference > Agreement_tolerance:
        raise ArithmeticError(f"Value and policy iteration differ by {max_difference}")

    for round_number, value in enumerate(history):
        print(f"Round {round_number}: v_pi({Start_wealth}) = {value:.10f}")
    print(f"Maximum policy evaluation residual: {max_residual:.3e}")
    print(f"Maximum absolute difference from Task 1: {max_difference:.3e}")

    differences = np.flatnonzero(policies[-1] != vi_policy)
    if differences.size:
        q_values = action_values(rewards, transitions, values)
        action_gaps = q_values[differences, policies[-1, differences]] - q_values[
            differences, vi_policy[differences]
        ]
        if np.any(np.abs(action_gaps) > Agreement_tolerance):
            raise ArithmeticError("Different final portfolios are not tied at the comparison tolerance")
        print(f"Different but numerically tied portfolios at wealth {Wealth_grid[differences].tolist()}")
    else:
        print("Final portfolios agree with Task 1 at every wealth level.")

    print("Table 1")
    print("Wealth | Initial | After first improvement | Final")
    first_improvement = min(1, len(policies) - 1)
    for wealth in Table_wealth:
        actions = policies[[0, first_improvement, -1], wealth - Lower]
        initial, improved, final = Portfolio_names[actions]
        print(f"{wealth:>6} | {initial:>7} | {improved:>23} | {final:>5}")

    path = Path.cwd() / "policy_iteration.pdf"
    save_figure(history, path)
    print(f"Figure 2: {path.name}")


if __name__ == "__main__":
    main()


