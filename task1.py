# %% [markdown]
# ## Task 1: Value Iteration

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

# %%
def save_figure(history, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 2), layout="constrained")
    sweeps = np.arange(history.size)
    ax.plot(sweeps, history, color="#174778", linewidth=1.8)
    ax.scatter(sweeps[-1], history[-1], color="#174778", s=17, zorder=3)
    ax.set(xlabel="Sweep $k$", ylabel=r"$v_k(x_0)$", xlim=(0, sweeps[-1] + 3))
    ax.set_yticks([0, 2, 4, 6])
    ax.grid(axis="y", color="#e2e8f0")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)

# %%
def main():
    rewards, transitions = build_market_model()
    values, greedy, history, sweep_change = value_iteration(rewards, transitions)
    sweeps = history.size - 1
    portfolio = Portfolio_names[greedy[Start_index]]
    print(f"Sweeps: {sweeps}")
    print(f"v_{sweeps}({Start_wealth}) = {values[Start_index]:.10f}")
    print(f"Greedy portfolio at {Start_wealth}: {portfolio}")
    print(f"Final maximum sweep change: {sweep_change:.3e}")
    script_file = globals().get("__file__")
    output_dir = Path(script_file).resolve().parent if script_file else Path.cwd()
    path = output_dir / "value_iteration.pdf"
    save_figure(history, path)
    print(f"Figure 1: {path}")


if __name__ == "__main__":
    main()


