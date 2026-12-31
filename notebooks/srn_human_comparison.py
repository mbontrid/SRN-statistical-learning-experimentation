# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.20",
#     "matplotlib>=3.10",
#     "numpy>=2.4",
#     "pandas>=3.0",
#     "scipy>=1.17",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="SRN and human sequence learning")

with app.setup(hide_code=True):
    import os
    import sys
    from concurrent.futures import ThreadPoolExecutor

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy import stats

    # Chart colours: one fixed colour per slot, one blue ramp for ordered series.
    INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
    SLOTS = ("Head", "Middle", "Tail")
    SLOT_COLOR = {"Head": "#257de0", "Middle": "#f47230", "Tail": "#00b894"}
    BLUES = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10,
        "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c2c2c2",
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2,
    })

    N_SYMBOLS = 30  # 3 heads + 24 middles + 3 tails
    TRIALS = 6480  # trials per participant: 10 sessions x 648


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Does a simple recurrent network learn sequences the way people do?

    Participants clicked targets that appeared one at a time. Unknown to them, the stream was
    made of three-item sequences **head → middle → tail**, where the head fixes the tail
    (`a…d`, `b…e`, `c…f`) and the middle is one of 24 unrelated items. The middle says nothing
    about the tail, so the tail can only be anticipated by **remembering the head across the
    middle item**.

    This notebook gives an Elman simple recurrent network (SRN) the same trials in the same
    order, then compares it with the reaction times people produced.

    *Reading online?* The controls only respond in the
    [interactive version](https://mbontrid.github.io/SRN-statistical-learning-experimentation/interactive/),
    which runs in your browser and takes a minute or two to get ready.
    """)
    return


@app.cell(hide_code=True)
def _(
    gains,
    generalisation,
    human_effects,
    human_effects_steady,
    loss_table,
    recovery,
):
    _steady = human_effects_steady["Tail vs head (%)"]
    _p_early, _p_steady = (stats.ttest_1samp(e["Tail vs head (%)"], 0).pvalue
                           for e in (human_effects, human_effects_steady))
    _fixed = loss_table.iloc[-1]
    _orig = loss_table.iloc[0]
    _g = gains.mean()
    _power = {s: (recovery[f"SRN, {s} strength|all"] > recovery["No memory|all"].quantile(0.95)).mean()
              for s in ("half", "full")}
    mo.callout(mo.md(f"""
    **Main results** (these numbers are computed below)

    1. **The data are 6 people with 10 sessions each, not 60 people.** The earlier notebooks restarted
       the network at each session, so it saw a tenth of what a participant saw.
    2. **The SRN can learn the task.** At the end of training, the earlier setup picks the right tail
       {_orig['Right tail out of 3']:.0%} of the time (chance is 33%). With a cross-entropy loss and no
       restarts it reaches {_fixed['Right tail out of 3']:.0%}.
    3. **It learns the rule, not a list of triplets.** On head–middle pairs it was never trained on, it
       picks the right tail {generalisation['Right tail out of 3'].iloc[-1]:.0%} of the time.
    4. **People seem to learn the rule too, but slowly.** Tail responses sped up more than head
       responses in {(_steady < 0).sum()} of 6 participants, after accounting for pointing distance and
       target position. This builds over sessions and is absent in the first. The group evidence is
       moderate: p = {_p_steady:.2f} assuming steady learning, p = {_p_early:.2f} assuming
       learning is fastest at the start.
    5. **Reaction times do not show that people used an SRN-like memory.** The SRN predicts them
       ({_g['SRN']:.2f}% less error), but so does the same network without memory
       ({_g['Network without memory']:.2f}%). Added on top of that control, the SRN brings no gain
       (error reduction {_g['SRN, added to no-memory network']:+.2f}%). Simulated data show the test would
       catch an SRN-driven effect of the expected size {_power['full']:.0%} of the time, but one half as
       large only {_power['half']:.0%} of the time.
    """), kind="info")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. The data

    `Results_TR_24.xls` holds 38,880 clicks with their reaction times. The trial counter restarts
    every 648 rows, giving 60 runs, and the project's first loader treated each run as a separate subject.

    The click coordinates let us check that. Each letter stands for a screen position, and that
    assignment was drawn separately for each participant. Runs by the same person should
    therefore share a layout.
    """)
    return


@app.cell
def _():
    # Tidy files made from the lab's Excel files by `uv run srn-data` (see src/srn/data.py).
    # notebook_location() is a folder on disk, or a web address on the published site.
    data_dir = mo.notebook_location() / "public"

    trials = pd.read_csv(str(data_dir / "tr24.csv"), dtype={"label": str})
    trials["run"] = (trials["trial"] == 1).cumsum() - 1
    trials["slot"] = (trials["trial"] - 1) % 3

    # Where each letter sat on screen in each run: the median click position.
    positions = trials.groupby(["run", "label"])[["x", "y"]].median().unstack("label").to_numpy()
    largest_shift = np.abs(positions[:, None] - positions[None]).max(axis=2)
    same_layout = largest_shift < 45  # pixels; neighbouring targets are over 80 apart
    return data_dir, same_layout, trials


@app.cell(hide_code=True)
def _(same_layout, trials):
    _fig, _ax = plt.subplots(figsize=(4.6, 4.3))
    _ax.imshow(same_layout, cmap=plt.matplotlib.colors.ListedColormap(["#eef4fb", "#257de0"]))
    _ax.set(xlabel="Run", ylabel="Run", title="Blue: the two runs share a screen layout")
    _ax.set_xticks(range(0, 60, 10)); _ax.set_yticks(range(0, 60, 10)); _ax.grid(False)
    _fig.tight_layout()

    _sequences = trials.groupby("run")["label"].agg("".join).nunique()
    mo.hstack([_fig, mo.md(f"""
    There are six clean blocks of ten runs: **six participants with ten sessions each**. The
    lab's own summary sheet in the same file agrees, listing S1–S6 with 20 half-session blocks.

    Two consequences:

    - A model of a participant must run through all **6,480 trials without a restart**.
    - The sample size for conclusions about people is **6**. The 60 runs also use only
      {_sequences} different trial orders, so they are not independent samples.
    """)], widths=[1, 1], align="center")
    return


@app.cell
def _(same_layout, trials):
    # Fail loudly if the file ever stops matching the design described above.
    assert (same_layout == (np.arange(60)[:, None] // 10 == np.arange(60) // 10)).all()
    assert (trials["participant"] == trials["run"] // 10 + 1).all()

    human = trials.copy()
    human["t"] = human.groupby("participant").cumcount()

    # Target position (median click) and the path from the previous target.
    _target = human.groupby(["participant", "label"])[["x", "y"]].transform("median")
    _previous = _target.groupby(human["run"]).shift()
    _dx, _dy = _target["x"] - _previous["x"], _target["y"] - _previous["y"]
    human["distance"] = np.hypot(_dx, _dy)
    human["dir_x"], human["dir_y"] = _dx / human["distance"], _dy / human["distance"]
    human["repeat"] = (human["label"] == human.groupby("run")["label"].shift(3)).astype(float)

    symbols, _codes = np.unique(human["label"], return_inverse=True)
    streams = _codes.reshape(6, TRIALS)  # what each participant saw, as integers
    slot_of_symbol = human.groupby("label")["slot"].first().loc[symbols].to_numpy()

    _triplets = streams.reshape(6, -1, 3)
    assert len(symbols) == N_SYMBOLS
    assert len(np.unique(_triplets[:, :, [0, 2]].reshape(-1, 2), axis=0)) == 3  # head fixes tail
    assert len(np.unique(_triplets.reshape(-1, 3), axis=0)) == 72  # 3 heads x 24 middles
    return human, slot_of_symbol, streams


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. What people learned

    If participants pick up the head–tail rule, responses to **tails** should speed up more than
    responses to **heads**. Heads are a good comparison: there are also three of them, equally
    frequent, but nothing in the sequence predicts which one comes next.
    """)
    return


@app.cell(hide_code=True)
def _(human):
    _ok = human[human["rt"].between(150, 989)]
    _m = _ok.groupby(["participant", "session", "slot"])["rt"].mean().unstack()
    _fig, _axes = plt.subplots(2, 3, figsize=(9.5, 5), sharex=True, sharey=True)
    for _p, _ax in zip(range(1, 7), _axes.flat):
        for _s, _name in enumerate(SLOTS):
            _ax.plot(_m.loc[_p].index, _m.loc[_p][_s], color=SLOT_COLOR[_name], label=_name)
        _ax.set_title(f"P{_p}")
        _ax.set_xticks([1, 4, 7, 10])
    _axes[0, 0].legend(ncols=3, fontsize=8, loc="lower left", handlelength=1.2, columnspacing=1)
    _fig.supxlabel("Session", color=MUTED, fontsize=10)
    _fig.supylabel("Mean reaction time (ms)", color=MUTED, fontsize=10)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Raw gaps between slots are not safe to interpret. Each letter keeps one screen position for a
    given person, so tails can be faster simply because they are closer or easier to reach. P1 is
    already about 100 ms faster on tails in session 1, and P5 is *slower* on tails throughout.

    So we model log reaction time separately for each participant, controlling for target
    identity (and so position), distance and direction from the previous target, session,
    fatigue within the session, and whether the same target appeared three trials ago. What
    remains is the question of interest: **does the tail speed up faster than the head as practice
    accumulates?** Standard errors allow for correlation between neighbouring trials (Newey–West,
    20 lags).

    The answer depends on how practice is assumed to work, so we show two versions: learning that is
    fastest at the start (equal gain per *doubling* of practice) and steady learning (equal gain
    per *session*).
    """)
    return


@app.function
def usable(human, low=150, high=989):
    """Trials kept for reaction-time analysis. 989 ms is the lab's own cut-off."""
    keep = human["rt"].between(low, high) & (human["trial"] > 3)
    return human[keep].assign(log_rt=lambda d: np.log(d["rt"]))


@app.function
def nuisance(d):
    """Predictors of reaction time that have nothing to do with sequence learning."""
    dummies = [pd.get_dummies(d[c]).iloc[:, 1:].to_numpy(float) for c in ("label", "session")]
    return np.column_stack([
        np.ones(len(d)), *dummies, np.log(d["distance"]), d["distance"] / 300,
        d["dir_x"], d["dir_y"], np.log(d["trial"]), d["repeat"],
    ])


@app.function
def ols_newey_west(X, y, lags=20):
    """Least squares with standard errors robust to autocorrelated residuals."""
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    bread = np.linalg.pinv(X.T @ X)
    score = X * (y - X @ beta)[:, None]
    meat = score.T @ score
    for lag in range(1, lags + 1):
        gamma = score[lag:].T @ score[:-lag]
        meat += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    return beta, np.sqrt(np.diag(bread @ meat @ bread))


@app.function
def practice_effects(human, high=989, per="doubling"):
    """Extra speed-up of middles and tails relative to heads.

    per="doubling" assumes each doubling of practice counts the same, so most learning is early.
    per="session" assumes every session counts the same.
    """
    rows = []
    for p, d in usable(human, high=high).groupby("participant"):
        practice = np.log2(d["t"] + 1) if per == "doubling" else d["t"] / 648
        practice = (practice - practice.mean()).to_numpy()
        X = np.column_stack([
            nuisance(d), practice, practice * (d["slot"] == 1), practice * (d["slot"] == 2),
        ])
        beta, se = ols_newey_west(X, d["log_rt"].to_numpy())
        rows.append({
            "Participant": f"P{p}",
            "Middle vs head (%)": 100 * beta[-2], "Middle z": beta[-2] / se[-2],
            "Tail vs head (%)": 100 * beta[-1], "Tail SE": 100 * se[-1], "Tail z": beta[-1] / se[-1],
        })
    return pd.DataFrame(rows)


@app.cell
def _(human):
    human_effects = practice_effects(human)
    human_effects_steady = practice_effects(human, per="session")
    human_effects_loose = practice_effects(human, per="session", high=1500)  # looser RT cut-off
    return human_effects, human_effects_loose, human_effects_steady


@app.cell(hide_code=True)
def _(human_effects, human_effects_loose, human_effects_steady):
    _fig, _axes = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True)
    _y, _text = np.arange(6)[::-1], []
    for _ax, _d, _unit in zip(_axes, (human_effects, human_effects_steady), ("doubling of practice", "session")):
        _e = _d["Tail vs head (%)"]
        _half = stats.t.ppf(0.975, 5) * _e.std() / np.sqrt(6)
        _ax.axvline(0, color=MUTED, lw=1)
        _ax.errorbar(_e, _y, xerr=1.96 * _d["Tail SE"], fmt="o", ms=8, color=SLOT_COLOR["Tail"], elinewidth=2)
        _ax.errorbar([_e.mean()], [-1.2], xerr=[_half], fmt="D", ms=8, color=INK, elinewidth=2)
        _ax.set_yticks([*_y, -1.2], [*_d["Participant"], "Mean of 6"])
        _ax.set(xlabel="Extra change in tail RT (%)", title=f"Per {_unit}")
        _ax.grid(axis="y", visible=False)
        _text.append(f"{_e.mean():.2f}% per {_unit} (95% CI {_e.mean() - _half:.2f} to {_e.mean() + _half:.2f}, "
                     f"p = {stats.ttest_1samp(_e, 0).pvalue:.3f})")
    _fig.tight_layout()

    _tab = pd.DataFrame({
        "Participant": human_effects["Participant"],
        "Tail z, per doubling": human_effects["Tail z"], "Tail z, per session": human_effects_steady["Tail z"],
        "Same, RT < 1500 ms": human_effects_loose["Tail z"], "Middle z, per session": human_effects_steady["Middle z"],
    }).round(2)
    _n = int((human_effects_steady["Tail z"] < -1.96).sum())
    _middle = stats.ttest_1samp(human_effects_steady["Middle vs head (%)"], 0).pvalue
    mo.vstack([
        _fig,
        mo.ui.table(_tab, selection=None, show_column_summaries=False),
        mo.md(f"""
    Left of zero means tails speed up more than heads; bars are 95% intervals. The group averages are
    {_text[0]} and {_text[1]}. Counted per session, {(human_effects_steady["Tail vs head (%)"] < 0).sum()} of 6
    participants lean towards a tail advantage and {_n} are individually clear. Middles, which nothing predicts, show no such gain
    over heads (p = {_middle:.2f}).

    The two versions disagree about significance, so this is moderate evidence from six people, not a
    settled result. The next figure shows why they disagree.
    """)])
    return


@app.function
def tail_gap_by_block(human):
    """Tail minus head log RT in each block, relative to session 10: (participants, 15 blocks).

    Session 1 is split into six blocks of 108 trials; later sessions are one block each.
    """
    gaps = []
    for _, d in usable(human).groupby("participant"):
        block = np.where(d["session"] == 1, (d["trial"] - 1) // 108, d["session"] + 4)
        columns = [nuisance(d)]
        for b in range(14):  # block 14, session 10, is the reference
            columns += [block == b, (block == b) & (d["slot"] == 1), (block == b) & (d["slot"] == 2)]
        beta = np.linalg.lstsq(np.column_stack(columns).astype(float), d["log_rt"], rcond=None)[0]
        gaps.append([*100 * beta[-42:].reshape(14, 3)[:, 2], 0.0])
    return np.array(gaps)


@app.cell
def _(human):
    tail_gaps = tail_gap_by_block(human)
    first_session_effects = practice_effects(human[human["session"] == 1])
    return first_session_effects, tail_gaps


@app.cell(hide_code=True)
def _(first_session_effects, tail_gaps):
    _x = np.array([*(np.arange(6) + 0.5) / 6, *np.arange(1.5, 10)]) + 0.5
    _mean = tail_gaps.mean(axis=0)
    _half = stats.t.ppf(0.975, 5) * tail_gaps.std(axis=0, ddof=1) / np.sqrt(6)
    _fig, _ax = plt.subplots(figsize=(8, 3.5))
    _ax.axvspan(0.5, 1.5, color="#f3f3f3", lw=0)
    _ax.axhline(0, color=MUTED, lw=1)
    _ax.plot(_x, tail_gaps.T, color=SLOT_COLOR["Tail"], lw=1, alpha=0.4)
    _ax.errorbar(_x, _mean, yerr=_half, color=INK, marker="o", ms=5, elinewidth=1.2)
    _ax.annotate("session 1,\nin six parts", (1, -15), ha="center", va="top", fontsize=8, color=MUTED)
    _ax.set(xticks=range(1, 11), ylim=(-19, 20), xlabel="Session", ylabel="Tail minus head RT,\nrelative to session 10 (%)",
            title="The tail advantage builds up late, not in the first session")
    _fig.tight_layout()

    _e = first_session_effects["Tail vs head (%)"]
    mo.vstack([_fig, mo.md(f"""
    Did people learn the rule in the first few minutes, too early for the test above to notice? It does not
    look like it. Within session 1 the tail gains nothing on the head ({_e.mean():+.2f}% per doubling of
    practice, p = {stats.ttest_1samp(_e, 0).pvalue:.2f}), and the gap to its final level is still open in
    sessions 2 and 3. It closes gradually afterwards. Thin lines are participants; black is the mean
    with 95% intervals.

    That late build-up is why the per-doubling version finds less: it gives most weight to the first
    session, where nothing happens. The per-session version was added after seeing this, so it needs
    confirming with new data.
    """)])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. The network

    At each step the network sees the current item $x_t$ and a copy of its own previous hidden
    state, the **context**, and predicts the next item:

    $$h_t = \tanh(U_{x_t} + W h_{t-1} + b_h), \qquad p_t = \text{softmax}(O h_t + b_o)$$

    After each trial it takes one gradient step on the surprisal $-\log p_t(x_{t+1})$. As in Elman's
    original, the context is treated as a plain input: error is not sent further back in time.

    The code follows the project's rule of staying readable. It uses only NumPy, with the gradients
    written out, and trains many independent networks side by side to save time.
    Setting `recurrent=False` cuts the context and gives the **network without memory** used as a
    control. `loss="mse"` reproduces the earlier notebooks.
    """)
    return


@app.class_definition
class SRN:
    """A batch of independent Elman networks trained online, one item at a time.

    Args:
        n_nets: number of independent networks.
        n_symbols: size of the vocabulary (one-hot input and output).
        n_hidden: hidden units, and so context units.
        lr: learning rate, one value or one per network.
        context_gain: scales the copied hidden state (the earlier notebooks' "momentum", 0.9).
        loss: "ce" (softmax + cross-entropy) or "mse" (sigmoid + mean squared error).
        recurrent: False removes the context, leaving a feed-forward network.
    """

    def __init__(self, n_nets, n_symbols, n_hidden=60, lr=0.05, context_gain=1.0,
                 loss="ce", recurrent=True, seed=0, dtype=np.float32):
        rng = np.random.default_rng(seed)

        def weights(*shape):
            return rng.uniform(-0.1, 0.1, (n_nets, *shape)).astype(dtype)

        self.U = weights(n_symbols, n_hidden)  # input -> hidden
        self.W = weights(n_hidden, n_hidden)  # context -> hidden
        self.O = weights(n_hidden, n_symbols)  # hidden -> output
        self.bh = np.zeros((n_nets, n_hidden), dtype)
        self.bo = np.zeros((n_nets, n_symbols), dtype)
        self.context = np.zeros((n_nets, n_hidden), dtype)
        self.lr = np.broadcast_to(np.asarray(lr, dtype), (n_nets,))[:, None]
        self.context_gain, self.loss, self.recurrent = context_gain, loss, recurrent
        self.nets = np.arange(n_nets)

    def forward(self, x):
        """Hidden state and output probabilities for input items x (one per network)."""
        a = self.U[self.nets, x] + self.bh
        if self.recurrent:
            a = a + (self.context[:, None] @ self.W)[:, 0]
        h = np.tanh(a)
        o = (h[:, None] @ self.O)[:, 0] + self.bo
        if self.loss == "ce":
            e = np.exp(o - o.max(axis=1, keepdims=True))
            return h, e / e.sum(axis=1, keepdims=True)
        return h, 1 / (1 + np.exp(-o))

    def gradients(self, x, target, h, p):
        """Error signals at the output and hidden layers."""
        d_out = p.copy()
        d_out[self.nets, target] -= 1
        if self.loss == "mse":
            d_out *= p * (1 - p) * 2 / p.shape[1]  # mean over outputs, as in torch.nn.MSELoss
        d_hid = (self.O @ d_out[:, :, None])[:, :, 0] * (1 - h**2)
        return d_out, d_hid

    def step(self, x, target=None):
        """Predict what follows x. If the target is given, learn from it."""
        h, p = self.forward(x)
        if target is not None:
            d_out, d_hid = self.gradients(x, target, h, p)
            step_out, step_hid = self.lr * d_out, self.lr * d_hid
            self.O -= h[:, :, None] * step_out[:, None]
            self.bo -= step_out
            self.U[self.nets, x] -= step_hid
            self.bh -= step_hid
            if self.recurrent:
                self.W -= self.context[:, :, None] * step_hid[:, None]
        self.context = self.context_gain * h
        return h, p


@app.function
def train(streams, groups=None, **settings):
    """Run one network per row of streams, learning online.

    Returns the networks and three arrays shaped like streams:
    prob: probability given to the item that appeared, before learning from it
    top: whether that item was the network's first choice among all items
    choice: whether it was the first choice among items of the same slot
    """
    n_nets, n_trials = streams.shape
    net = SRN(n_nets, settings.pop("n_symbols", N_SYMBOLS), **settings)
    groups = np.zeros(net.bo.shape[1], int) if groups is None else groups
    prob = np.full(streams.shape, 1 / net.bo.shape[1])
    top, choice = np.zeros(streams.shape, bool), np.zeros(streams.shape, bool)
    for t in range(1, n_trials):
        y = streams[:, t]
        _, p = net.step(streams[:, t - 1], y)
        prob[:, t] = p[net.nets, y]
        top[:, t] = p.argmax(axis=1) == y
        choice[:, t] = np.where(groups == groups[y][:, None], p, -1).argmax(axis=1) == y
    return net, prob, top, choice


@app.function
def probe(net, before, head, middle):
    """Show before -> head -> middle without learning; return hidden state and prediction."""
    saved = net.context
    net.context = np.zeros_like(saved)
    for item in (before, head, middle):
        h, p = net.step(np.broadcast_to(item, net.nets.shape))
    net.context = saved
    return h, p


@app.cell(hide_code=True)
def _():
    def _check(loss):
        """Compare the hand-written gradients with finite differences."""
        rng = np.random.default_rng(0)
        net = SRN(2, 7, n_hidden=5, loss=loss, dtype=np.float64)
        net.context = rng.normal(size=(2, 5))
        x, y = np.array([1, 4]), np.array([3, 0])

        def value():
            _, p = net.forward(x)
            if loss == "ce":
                return -np.log(p[net.nets, y]).sum()
            return ((p - np.eye(7)[y]) ** 2).mean(axis=1).sum()

        h, p = net.forward(x)
        d_out, d_hid = net.gradients(x, y, h, p)
        analytic = {
            "O": h[:, :, None] * d_out[:, None], "W": net.context[:, :, None] * d_hid[:, None],
            "U": np.eye(7)[x][:, :, None] * d_hid[:, None], "bh": d_hid, "bo": d_out,
        }
        worst = 0.0
        for name, grad in analytic.items():
            weight = getattr(net, name)
            for i in np.ndindex(weight.shape):
                old = weight[i]
                weight[i] = old + 1e-5; up = value()
                weight[i] = old - 1e-5; down = value()
                weight[i] = old
                worst = max(worst, abs((up - down) / 2e-5 - grad[i]))
        assert worst < 1e-7, (loss, worst)
        return worst

    mo.md(f"""
    *Gradient check:* the hand-written gradients match finite differences for every weight. The
    largest error is {_check("ce"):.0e} for cross-entropy and {_check("mse"):.0e} for squared error.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Why the earlier network did not learn

    The earlier notebooks reported about 2% correct on tails, below what guessing would give. Two
    things were responsible:

    - **The loss.** `MSELoss` averages over all 30 outputs, and the sigmoid shrinks the gradient
      further. A learning rate of 0.7 is then tiny in effect. The network mostly learned
      that every item is rare.
    - **The restarts.** Each session began with fresh random weights.

    The table changes one at a time, scoring the last 100 triplets of each run.
    """)
    return


@app.cell
def _(slot_of_symbol, streams):
    _setups = {
        "Squared error, as before": dict(n_hidden=30, lr=0.7, context_gain=0.9, loss="mse"),
        "Cross-entropy": dict(n_hidden=60, lr=0.05),
    }
    _rows = []
    for _name, _kw in _setups.items():
        for _restart in (True, False):
            _s = streams.reshape(60, 648) if _restart else np.tile(streams, (4, 1))
            _, _, _top, _choice = train(_s, groups=slot_of_symbol, **_kw)
            _rows.append({
                "Loss": _name, "Restarted each session": "yes" if _restart else "no",
                "Tail is first choice of 30": _top[:, 2::3][:, -100:].mean(),
                "Right tail out of 3": _choice[:, 2::3][:, -100:].mean(),
            })
    loss_table = pd.DataFrame(_rows)
    mo.ui.table(loss_table, selection=None, show_column_summaries=False, format_mapping={
        "Tail is first choice of 30": "{:.0%}".format, "Right tail out of 3": "{:.0%}".format})
    return (loss_table,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Try it

    The network learns the six participants' real sequences. Dotted lines show the best score
    possible for each slot: 1 for tails, about 1/3 for heads, 1/24 for middles.
    """)
    return


@app.cell(hide_code=True)
def _():
    ui_hidden = mo.ui.slider(10, 100, 10, value=60, label="Hidden units", show_value=True, debounce=True)
    ui_lr = mo.ui.dropdown(["0.01", "0.02", "0.05", "0.1", "0.2"], value="0.05", label="Learning rate")
    ui_gain = mo.ui.slider(0, 1, 0.1, value=1, label="Context strength", show_value=True, debounce=True)
    mo.hstack([ui_hidden, ui_lr, ui_gain], justify="start", gap=2)
    return ui_gain, ui_hidden, ui_lr


@app.cell(hide_code=True)
def _(streams, ui_gain, ui_hidden, ui_lr):
    _, _prob, _, _ = train(np.tile(streams, (2, 1)), n_hidden=ui_hidden.value,
                           lr=float(ui_lr.value), context_gain=ui_gain.value)
    _curve = _prob.reshape(12, 60, 36, 3).mean(axis=(0, 2))  # 60 bins of 36 triplets
    _x = np.arange(1, 61) / 6
    _fig, _ax = plt.subplots(figsize=(8, 3.4))
    for _s, _best in enumerate((1 / 3, 1 / 24, 1)):
        _ax.axhline(_best, color=SLOT_COLOR[SLOTS[_s]], lw=1, ls=":")
        _ax.plot(_x, _curve[:, _s], color=SLOT_COLOR[SLOTS[_s]], label=SLOTS[_s])
    _ax.set(ylim=(0, 1.04), xlim=(0, 10.1), xlabel="Session",
            ylabel="Probability given to\nthe item that appeared", title="SRN learning curve, mean of 12 networks")
    _ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Setting the context strength to 0 leaves tails at 1/3: the network then knows that *a* tail is
    coming, but not which one. With 60 hidden units, a learning rate of 0.1 learns the rule and then loses
    it again, because every update is made on a single trial and later updates overwrite the
    head's trace.

    ## 5. Rule or memorised list?

    The earlier notebook ended on a worry: there are only 72 possible triplets, so the network
    may simply memorise them. We test this directly by leaving 12 head–middle pairs out of training
    (four per head) and asking for the tail after those pairs. Someone who had memorised
    triplets would be guessing, at 33%.
    """)
    return


@app.cell
def _():
    HEADS, TAILS, MIDDLES = np.arange(3), np.arange(3, 6), np.arange(6, 30)

    def make_stream(rng, middles, n_triplets, exclude=()):
        """Shuffled blocks containing each allowed triplet once, as in the experiment."""
        allowed = np.array([(h, m, h + 3) for h in HEADS for m in middles if (h, m) not in exclude])
        n_blocks = -(-n_triplets // len(allowed))
        blocks = [allowed[rng.permutation(len(allowed))] for _ in range(n_blocks)]
        return np.concatenate(blocks)[:n_triplets].ravel()

    def picks_right_tail(net, head, middle):
        """Forced choice among the three tails, averaged over the item before the head."""
        hits = [probe(net, tail, head, middle)[1][:, 3:6].argmax(axis=1) == head for tail in TAILS]
        return np.mean(hits, axis=0)

    return HEADS, MIDDLES, TAILS, make_stream, picks_right_tail


@app.cell
def _(HEADS, MIDDLES, TAILS, make_stream, picks_right_tail):
    # Middles 0-3 are never shown after head 0, 4-7 never after head 1, 8-11 never after head 2.
    held_out = {(h, 6 + 4 * h + j) for h in HEADS for j in range(4)}
    _n = 16
    _rng = np.random.default_rng(1)
    _streams = np.array([make_stream(_rng, MIDDLES, 1080, held_out) for _ in range(_n)])
    _net = SRN(_n, 30, n_hidden=60, lr=0.05, seed=1)
    _rows, hidden_maps = [], {}
    for _t in range(1, _streams.shape[1]):
        _net.step(_streams[:, _t - 1], _streams[:, _t])
        _done = (_t + 1) / 3
        if _done in (72, 360, 1080):
            # Hidden state after each head-middle pair: shape (72 pairs, networks, units)
            _states = np.array([probe(_net, TAILS[0], h, m)[0] for h in HEADS for m in MIDDLES])
            _by_head = _states.reshape(3, 24, _n, 60)
            _total = ((_states - _states.mean(0)) ** 2).sum(axis=(0, 2))
            _between = 24 * ((_by_head.mean(1) - _states.mean(0)) ** 2).sum(axis=(0, 2))
            _score = np.mean([picks_right_tail(_net, h, m) for h, m in sorted(held_out)], axis=0)
            _seen = [(h, m) for h in HEADS for m in MIDDLES[12:]]
            _rows.append({
                "Triplets seen": int(_done),
                "Trained pairs": np.mean([picks_right_tail(_net, h, m) for h, m in _seen]),
                "Right tail out of 3": _score.mean(),
                "SE over networks": _score.std(ddof=1) / np.sqrt(_n),
                "Hidden variance due to head": (_between / _total).mean(),
            })
            hidden_maps[int(_done)] = _states[:, 0]
    generalisation = pd.DataFrame(_rows)
    return generalisation, held_out, hidden_maps


@app.cell(hide_code=True)
def _(HEADS, MIDDLES, generalisation, held_out, hidden_maps):
    _fig, _axes = plt.subplots(1, 3, figsize=(9.5, 3.4))
    _new = np.array([(h, m) in held_out for h in HEADS for m in MIDDLES])
    _head = np.repeat(HEADS, 24)
    for _ax, (_n, _h) in zip(_axes, hidden_maps.items()):
        _u, _s, _ = np.linalg.svd(_h - _h.mean(0), full_matrices=False)
        _xy = _u[:, :2] * _s[:2]
        for _k, (_name, _c) in enumerate(zip("abc", ("#257de0", "#f47230", "#00b894"))):
            _a, _b = (_head == _k) & ~_new, (_head == _k) & _new
            _ax.scatter(*_xy[_a].T, s=34, color=_c, edgecolor="white", lw=0.6, label=f"head {_name}")
            _ax.scatter(*_xy[_b].T, s=34, facecolor="white", edgecolor=_c, lw=1.6)
        _ax.set_title(f"After {_n} triplets"); _ax.set_xticks([]); _ax.set_yticks([])
    _axes[0].legend(fontsize=8, handletextpad=0.2)
    _fig.supxlabel("Hidden state after the middle item, first two principal components "
                   "(hollow: pair never trained)", color=MUTED, fontsize=9)
    _fig.tight_layout()
    _pct = "{:.0%}".format
    mo.vstack([
        mo.ui.table(generalisation.rename(columns={"Right tail out of 3": "Pairs never trained"}),
                    selection=None, show_column_summaries=False, format_mapping={
                        "Trained pairs": _pct, "Pairs never trained": _pct,
                        "SE over networks": "{:.1%}".format, "Hidden variance due to head": _pct}),
        _fig,
        mo.md("""
    The network handles pairs it has never seen as well as trained ones, so it is not storing
    triplets. The hidden states show how: with training, the states after the middle item sort
    themselves by which head came before, whatever the middle was. The maps show one network; the
    table averages 16.
    """)])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Does variety in the middle help?

    In Gómez's (2002) study of rules of this form, people learned them best when the middle item was
    most variable. This experiment used 24 middles for the same reason. Here networks get the same number of triplets but
    2, 6, 12 or 24 different middles, and are tested on **middle items they have never seen**.
    """)
    return


@app.cell
def _(HEADS, make_stream, picks_right_tail):
    _sizes, _n = (2, 6, 12, 24), 32
    _rng = np.random.default_rng(0)
    _streams = np.array([
        make_stream(_rng, 6 + _rng.permutation(24)[:_k], 576) for _k in _sizes for _ in range(_n)])
    _net = SRN(len(_streams), 36, n_hidden=60, lr=0.05)  # items 30-35 are never trained
    _rows = []
    for _t in range(1, _streams.shape[1]):
        _net.step(_streams[:, _t - 1], _streams[:, _t])
        if (_t + 1) % 432 == 0:
            _score = np.mean([picks_right_tail(_net, h, m) for h in HEADS for m in range(30, 36)], axis=0)
            for _k, _s in zip(_sizes, _score.reshape(len(_sizes), _n)):
                _rows.append({"Triplets seen": (_t + 1) // 3, "Middles": _k,
                              "score": _s.mean(), "se": _s.std(ddof=1) / np.sqrt(_n)})
    variability = pd.DataFrame(_rows)
    return (variability,)


@app.cell(hide_code=True)
def _(variability):
    _fig, _ax = plt.subplots(figsize=(7, 3.4))
    for _c, (_n, _d) in zip(BLUES, variability.groupby("Triplets seen")):
        _ax.errorbar(range(4), _d["score"], yerr=1.96 * _d["se"], color=_c, marker="o", ms=7, elinewidth=1.5)
        _ax.annotate(f"{_n} triplets", (3, _d["score"].iloc[-1]), xytext=(12, 0),
                     textcoords="offset points", va="center", fontsize=9)
    _ax.axhline(1 / 3, color=MUTED, lw=1, ls=":")
    _ax.annotate("guessing", (0, 1 / 3), xytext=(-18, -11), textcoords="offset points", fontsize=8, color=MUTED)
    _ax.set_xticks(range(4), [2, 6, 12, 24])
    _ax.set(ylim=(0.2, 1.05), xlim=(-0.3, 3.9), xlabel="Number of different middle items",
            ylabel="Right tail out of 3", title="Early in learning, the two extremes do best")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md("""
    Early on the curve is **U-shaped**: few middles or many middles beat an intermediate number. The
    difference concerns speed, since all conditions approach 100% with enough training. Bars show
    95% intervals over 32 networks.
    """)])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Does the SRN predict human reaction times?

    If people anticipate items as the SRN does, they should be slower on items the SRN finds
    surprising. For every trial we take the network's surprisal, $-\log_2 p$, just before it learns
    from that trial, and ask how much it improves the reaction-time model of section 2.

    A good fit alone proves little, since many models can find the same trials surprising. The SRN
    is therefore compared with simpler accounts:

    | Model | What it knows |
    |---|---|
    | Item recency | how often each item appeared recently, ignoring order |
    | Previous item | which item follows which |
    | Item two back | the head–tail rule itself, learned by counting |
    | Whole triplet | memorised triplets |
    | Network without memory | the same network with its context removed |

    To keep the comparison fair, scores are **out of sample** (fit on four fifths of each session, scored on the
    remaining fifth, in turn), and each model's learning or forgetting rate for a participant is
    chosen using only the **other five** participants.
    """)
    return


@app.function
def network_grid(streams, sizes=(15, 30, 60), rates=(0.01, 0.02, 0.05, 0.1, 0.2), seeds=4):
    """Train the SRN and its memoryless twin on every participant, for each size and learning rate.

    Returns:
        surprisal[name, size]: mean over networks, (rates, participants, trials)
        tail_prob[name, size]: probability given to the right tail in session 10, one per rate
    """
    def run(job):
        name, size = job
        _, prob, _, _ = train(
            np.repeat(np.tile(streams, (len(rates), 1)), seeds, axis=0), n_hidden=size,
            recurrent=name == "SRN", seed=2, lr=np.repeat(rates, 6 * seeds))
        shape = (len(rates), 6, seeds, TRIALS)
        bits = -np.log2(np.maximum(prob, 1e-9)).reshape(shape).mean(axis=2)
        return bits, prob.reshape(shape)[..., -648:][..., 2::3].mean(axis=(1, 2, 3))

    jobs = [(name, size) for size in sizes for name in ("SRN", "Network without memory")]
    with ThreadPoolExecutor(3) as pool:
        done = dict(zip(jobs, pool.map(run, jobs)))
    return {j: d[0] for j, d in done.items()}, {j: d[1] for j, d in done.items()}


@app.function
def counting_surprisal(streams, context, keep, prior=0.5):
    """Surprisal of a learner that counts items after each context and forgets over time.

    context(stream, t) names the context; each past count is multiplied by keep every trial.
    """
    out = np.zeros(streams.shape)
    for p, stream in enumerate(streams.tolist()):
        counts, totals, weight = {}, {}, 1.0  # growing weights are equivalent to decaying counts
        for t, item in enumerate(stream):
            c = context(stream, t) if t > 1 else None
            seen, total = counts.get((c, item), 0.0), totals.get(c, 0.0)
            out[p, t] = (seen + prior * weight) / (total + prior * weight * N_SYMBOLS)
            counts[c, item], totals[c] = seen + weight, total + weight
            weight /= keep
    return -np.log2(out)


@app.function
def rt_data(human, slot=None):
    """Per participant: trial number, nuisance predictors, log RT and cross-validation fold."""
    d = usable(human)
    d = d if slot is None else d[d["slot"] == slot]
    return [(g["t"].to_numpy(), nuisance(g), g["log_rt"].to_numpy(),
             (g["trial"].to_numpy() - 1) * 5 // 648) for _, g in d.groupby("participant")]


@app.function
def cv_error(X, Y, fold):
    """Squared error on held-out fifths, for one or many columns of outcomes Y."""
    parts = [(X[fold == k], Y[fold == k]) for k in range(5)]
    xx, xy = [a.T @ a for a, _ in parts], [a.T @ b for a, b in parts]
    error = 0.0
    for k, (a, b) in enumerate(parts):
        beta = np.linalg.lstsq(sum(xx) - xx[k], sum(xy) - xy[k], rcond=None)[0]
        error = error + ((b - a @ beta) ** 2).sum(axis=0)
    return error


@app.function
def added_value(data, new, old=None, outcomes=None):
    """% drop in held-out error from adding predictor new, per participant.

    new and old are (participants, trials). outcomes replaces the real reaction times, with one
    column per simulated experiment.
    """
    out = []
    for p, (t, X, y, fold) in enumerate(data):
        y = y if outcomes is None else outcomes[p]
        base = X if old is None else np.column_stack([X, old[p, t]])
        out.append(100 * (1 - cv_error(np.column_stack([base, new[p, t]]), y, fold) / cv_error(base, y, fold)))
    return np.array(out)


@app.function
def choose_setting(data, candidates):
    """For each participant, the candidate that works best for the other five."""
    gain = np.array([added_value(data, c) for c in candidates])
    best = [np.delete(gain, p, axis=1).mean(axis=1).argmax() for p in range(6)]
    return np.array([candidates[best[p], p] for p in range(6)])


@app.function
def simulate_people(data, signal, strength, n_experiments, rng):
    """Reaction times of people whose speed truly depends on signal.

    The effect is strength times the size fitted to the real data. The noise is each person's real
    residuals, shifted in time by a random amount, which keeps its autocorrelation.
    """
    outcomes = []
    for p, (t, X, y, _) in enumerate(data):
        design = np.column_stack([X, signal[p, t]])
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        noise = y - design @ beta
        mean = X @ beta[:-1] + strength * beta[-1] * signal[p, t]
        outcomes.append(np.column_stack(
            [mean + np.roll(noise, rng.integers(len(noise))) for _ in range(n_experiments)]))
    return outcomes


@app.function
def compare_with_people(human, streams, n_experiments=200):
    """Train every model on the participants' trials and compute everything section 6 reports."""
    data, tails = rt_data(human), rt_data(human, slot=2)
    networks, tail_prob = network_grid(streams)
    contexts = {
        "Item recency": lambda s, t: 0,
        "Previous item": lambda s, t: s[t - 1],
        "Item two back": lambda s, t: s[t - 2],
        "Whole triplet": lambda s, t: (s[t - 2], s[t - 1]),
    }
    # Every model: (settings, participants, trials). The main comparison uses 60 hidden units.
    surprisal = {
        name: np.array([counting_surprisal(streams, c, keep) for keep in (1, 0.99, 0.95, 0.9)])
        for name, c in contexts.items()
    } | {name: networks[name, 60] for name in ("Network without memory", "SRN")}
    best = {name: choose_setting(data, s) for name, s in surprisal.items()}
    srn, control = best["SRN"], best["Network without memory"]

    gains = pd.DataFrame(
        {name: added_value(data, s) for name, s in best.items()} | {
            "SRN, added to item recency": added_value(data, srn, best["Item recency"]),
            "SRN, added to no-memory network": added_value(data, srn, control),
            "Same, tail trials only": added_value(tails, srn, control),
        }, index=[f"P{p}" for p in range(1, 7)])

    srn_z = []
    for p, (t, X, y, _) in enumerate(data):
        beta, se = ols_newey_west(np.column_stack([X, srn[p, t]]), y)
        srn_z.append(beta[-1] / se[-1])

    # The same comparison at every size and learning rate.
    grid = []
    for size in (15, 30, 60):
        rival = choose_setting(data, networks["Network without memory", size])
        for i, rate in enumerate((0.01, 0.02, 0.05, 0.1, 0.2)):
            s = networks["SRN", size][i]
            extra = added_value(data, s, rival)
            grid.append({
                "Hidden units": size, "Learning rate": rate,
                "Tail probability": tail_prob["SRN", size][i],
                "SRN alone": added_value(data, s).mean(),
                "SRN added to no-memory network": extra.mean(), "CI half-width": 2.571 * extra.std(ddof=1) / 6**0.5,
            })

    # Repeat the key comparison on simulated people whose speed has a known cause.
    rng = np.random.default_rng(0)
    is_tail = [human.loc[human["participant"] == p + 1, "slot"].to_numpy()[d[0]] == 2 for p, d in enumerate(data)]
    recovery = {}
    for world, signal, strength in (
        ("No memory", control, 1), ("SRN, half strength", srn, 0.5),
        ("SRN, full strength", srn, 1), ("SRN, double strength", srn, 2),
    ):
        people = simulate_people(data, signal, strength, n_experiments, rng)
        recovery[f"{world}|all"] = added_value(data, srn, control, people).mean(axis=0)
        people = [y[keep] for y, keep in zip(people, is_tail)]
        recovery[f"{world}|tails"] = added_value(tails, srn, control, people).mean(axis=0)
    return {"gains": gains, "srn_z": pd.DataFrame({"z": srn_z}), "recovery": pd.DataFrame(recovery),
            "grid": pd.DataFrame(grid)}


@app.cell(hide_code=True)
def _():
    # Section 6 is slow in a browser, so the online version starts from results saved when the
    # site was built. Everywhere else they are always computed.
    in_browser = sys.platform == "emscripten"
    ui_recompute = mo.ui.run_button(label="Recompute this section in the browser (several minutes)")
    mo.vstack([mo.md("*This section shows results saved when the site was built.*"), ui_recompute]) if in_browser else None
    return in_browser, ui_recompute


@app.cell
def _(data_dir, human, in_browser, streams, ui_recompute):
    _tables, _folder = ("gains", "srn_z", "recovery", "grid"), data_dir / "results"
    if in_browser and not ui_recompute.value:
        results = {k: pd.read_csv(str(_folder / f"{k}.csv"), index_col=0) for k in _tables}
    else:
        results = compare_with_people(human, streams)
    if os.environ.get("SRN_SAVE_RESULTS"):  # set when building the site
        _folder.mkdir(exist_ok=True)
        for _k in _tables:
            results[_k].to_csv(_folder / f"{_k}.csv")
    gains, srn_z, recovery, grid = (results[k] for k in _tables)
    return gains, grid, recovery, srn_z


@app.cell(hide_code=True)
def _(gains, srn_z):
    _fig, _ax = plt.subplots(figsize=(8, 4.4))
    _n = len(gains.columns)
    _y = np.array([_n - i - (0.6 if i >= 6 else 0) for i in range(_n)])
    _ax.axvline(0, color=MUTED, lw=1)
    for _yy, _name in zip(_y, gains.columns):
        _ax.scatter(gains[_name], [_yy] * 6, s=40, color="#84b9f3", edgecolor="white", lw=0.8)
        _ax.scatter(gains[_name].mean(), _yy, s=70, marker="D", color=INK, zorder=3)
    _ax.set_yticks(_y, gains.columns)
    _ax.set(xlabel="Drop in held-out prediction error (%)",
            title="Circles: participants. Diamond: mean")
    _ax.grid(axis="y", visible=False)
    _fig.tight_layout()

    _m = gains.mean()
    _d = gains["SRN, added to no-memory network"]
    _tail = gains["Same, tail trials only"]
    _half, _half_tail = (stats.t.ppf(0.975, 5) * v.std() / np.sqrt(6) for v in (_d, _tail))
    mo.vstack([
        _fig,
        mo.md(f"""
    **Taken alone, the SRN looks convincing.** Reaction times rise with its surprisal in
    {(srn_z["z"] > 1.96).sum()} of 6 participants (z from {srn_z["z"].min():.1f} to {srn_z["z"].max():.1f}).

    **The control removes that reading.** The network without memory cannot represent the head–tail
    rule, yet predicts reaction times about as well ({_m['Network without memory']:.2f}% against
    {_m['SRN']:.2f}%). The further error reduction from adding the SRN on top is {_d.mean():+.2f}% (95% CI
    {_d.mean() - _half:+.2f} to {_d.mean() + _half:+.2f}; negative means worse predictions). On tail
    trials, where memory for the head should matter most, it is {_tail.mean():+.2f}%
    ({_tail.mean() - _half_tail:+.2f} to {_tail.mean() + _half_tail:+.2f}).

    What the networks share is trial-by-trial learning, which makes recently seen items less
    surprising. Simple item recency captures part of this on its own
    ({_m['Item recency']:.2f}%), while counting the head–tail rule directly gives
    {_m['Item two back']:.2f}%. All of these effects are small: under 2% of the error left after
    pointing movements are accounted for.
    """),
        mo.accordion({"Values per participant": mo.ui.table(
            gains.T.round(2).rename_axis("Model").reset_index(), selection=None, show_column_summaries=False)}),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Would we have noticed?

    Finding no gain only means something if the analysis could have found one. So we invent people
    whose reaction times really are driven by a known model, using the participants' own trials and
    noise, and run the same comparison on them: 200 simulated experiments of six people for each case.
    "Full strength" means the SRN affects their speed as strongly as its fit to the real data suggests
    when no other model competes.
    """)
    return


@app.cell(hide_code=True)
def _(gains, recovery):
    _observed = {"all": gains["SRN, added to no-memory network"].mean(), "tails": gains["Same, tail trials only"].mean()}
    _worlds = list(dict.fromkeys(c.split("|")[0] for c in recovery))
    _fig, _axes = plt.subplots(1, 2, figsize=(9.5, 2.9), sharey=True)
    for _ax, _which, _title in zip(_axes, ("all", "tails"), ("All trials", "Tail trials only")):
        for _i, _w in enumerate(_worlds):
            _lo, _mid, _hi = recovery[f"{_w}|{_which}"].quantile([0.05, 0.5, 0.95])
            _ax.plot([_lo, _hi], [-_i, -_i], color="#338ced", lw=6, alpha=0.45, solid_capstyle="round")
            _ax.plot(_mid, -_i, "o", ms=8, color="#1b64be")
        _ax.axvline(_observed[_which], color=INK, lw=1.5, ls="--")
        _ax.set(title=_title, xlabel="Error reduction from adding the SRN (%)", ylim=(-3.6, 0.6))
        _ax.set_yticks(-np.arange(4), _worlds); _ax.grid(axis="y", visible=False)
    _axes[0].annotate("real data", (_observed["all"], 0.42), xytext=(6, 0), textcoords="offset points", fontsize=8, va="center")
    _fig.tight_layout()

    def _detected(world, which):
        """Share of experiments beyond 95% of those simulated without memory."""
        return (recovery[f"{world}|{which}"] > recovery[f"No memory|{which}"].quantile(0.95)).mean()

    mo.vstack([_fig, mo.md(f"""
    Bars cover 90% of simulated experiments. If people's speed followed the SRN at **full strength, the
    analysis would notice {_detected("SRN, full strength", "all"):.0%} of the time**, and
    {(recovery["SRN, full strength|all"] <= _observed["all"]).mean():.0%} of those experiments give a result as low as
    the real one. The real data look like people whose speed follows the network without memory.

    The check also shows the limits. At half strength the effect is found only
    {_detected("SRN, half strength", "all"):.0%} of the time, so a **weak** SRN-like influence cannot be ruled out. Tail
    trials alone are too few to decide: even at full strength they reveal the effect
    {_detected("SRN, full strength", "tails"):.0%} of the time.
    """)])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Does it depend on the settings?

    The 60 hidden units used above were chosen because the SRN learns the rule well with them. Here is
    the same comparison for three network sizes and five learning rates.
    """)
    return


@app.cell(hide_code=True)
def _(grid):
    _fig, _axes = plt.subplots(1, 3, figsize=(10, 3.4))
    _titles = {"Tail probability": "Does the SRN learn the rule?", "SRN alone": "SRN alone",
               "SRN added to no-memory network": "SRN added to control"}
    for _ax, (_col, _title) in zip(_axes, _titles.items()):
        for _k, (_c, (_size, _d)) in enumerate(zip((BLUES[0], BLUES[1], BLUES[3]), grid.groupby("Hidden units"))):
            _err = _d["CI half-width"] if _col.startswith("SRN added") else None
            _ax.errorbar(np.arange(5) + 0.1 * (_k - 1), _d[_col], yerr=_err, color=_c, marker="o", ms=6,
                         elinewidth=1.2, label=f"{_size} units")
        _ax.set_xticks(range(5), _d["Learning rate"])
        _ax.set(title=_title, xlabel="Learning rate", ylabel="Error reduction (%)")
    _axes[0].set(ylabel="Probability of the right\ntail in session 10", ylim=(0, 1.03))
    _axes[0].axhline(1 / 3, color=MUTED, lw=1, ls=":")
    _axes[2].axhline(0, color=MUTED, lw=1)
    _axes[2].set_ylim(-1, 1)
    _axes[0].legend(fontsize=8)
    _fig.tight_layout()

    _extra = grid["SRN added to no-memory network"]
    _clear = int((_extra - grid["CI half-width"] > 0).sum())
    _best, _learner = grid.loc[grid["SRN alone"].idxmax()], grid.loc[grid["Tail probability"].idxmax()]
    mo.vstack([_fig, mo.md(f"""
    **The conclusion does not depend on the settings.** Across all {len(grid)} combinations, adding the SRN to the
    control changes the error reduction by {_extra.min():+.2f} to {_extra.max():+.2f} points, and in {_clear} of them is
    the gain reliably above zero (95% intervals).

    What does depend on them is whether the SRN learns the rule at all, so section 4's success is not
    automatic. The two goals even pull apart: the settings that fit reaction times best
    ({_best["Hidden units"]:.0f} units, rate {_best["Learning rate"]}) give the right tail a probability of
    {_best["Tail probability"]:.2f}, no better than guessing among the three, while the best learner
    ({_learner["Hidden units"]:.0f} units, rate {_learner["Learning rate"]}) reaches {_learner["Tail probability"]:.2f}.
    """)])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. The second dataset: does earlier learning help or hurt?

    `stim_Learning_S1.xlsx` contains one participant's stimuli but no responses, so only the network
    can be examined. Four two-item "words" (800 presentations) are followed by four three-item words
    (1,000 presentations) built from the same 12 items. Every three-item word *starts* with an item
    that used to *end* a word. We compare networks that saw both languages with networks that start
    at the second.
    """)
    return


@app.cell
def _(data_dir):
    _raw = pd.read_csv(str(data_dir / "stim_s1.csv"))
    _items = _raw["item"].to_numpy() - 1
    _start = int((_raw["language"] == 1).sum())
    assert (_raw["language"].iloc[_start:] == 2).all()

    _n = 24
    _settings = dict(n_symbols=12, n_hidden=60, lr=0.05)
    _, _both, _, _ = train(np.tile(_items, (_n, 1)), **_settings)
    _, _fresh, _, _ = train(np.tile(_items[_start:], (_n, 1)), **_settings)
    # Drop the first word: its first item has no predecessor in the fresh networks.
    transfer = {
        "Learned the first language": _both[:, _start:].reshape(_n, -1, 3)[:, 1:],
        "Started fresh": _fresh.reshape(_n, -1, 3)[:, 1:],
    }
    return (transfer,)


@app.cell(hide_code=True)
def _(transfer):
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for _ax, _pos in zip(_axes, (1, 2)):
        for (_name, _p), _c in zip(transfer.items(), ("#1b64be", "#f47230")):
            _smooth = _p[:, :400, _pos].reshape(len(_p), 20, 20).mean(axis=(0, 2))
            _ax.plot(np.arange(20) * 20 + 10, _smooth, color=_c, label=_name)
        _ax.set(title=f"Item {_pos + 1} of the word", xlabel="Words seen in the second language", ylim=(0, 1.02))
    _axes[0].set_ylabel("Probability given to\nthe item that appeared")
    _axes[1].legend(loc="lower right", fontsize=9)
    _fig.tight_layout()

    _first = {k: v[:, :20, 1].mean() for k, v in transfer.items()}
    _later = {k: v[:, 20:200, 1].mean() for k, v in transfer.items()}
    _a, _b = transfer
    mo.vstack([_fig, mo.md(f"""
    Earlier learning **hurts first, then helps**. Over the first 20 words, experienced networks give the
    second item a probability of {_first[_a]:.2f} against {_first[_b]:.2f} for fresh ones, because they
    still expect the old word to have ended. Over the next 180 words they are ahead
    ({_later[_a]:.2f} against {_later[_b]:.2f}). This is a prediction that response times from this
    experiment could test. It rests on a single stimulus order.
    """)])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. What can and cannot be concluded

    - **The SRN is able to learn this task** from the same input a participant received, and learns
      it as a general rule. Its earlier failure came from the loss function and the restarts.
    - **People's reaction times do not follow this SRN's expectations** beyond what a network unable
      to learn the rule already explains. A strong influence would have been detected; a weak one
      might not. This concerns the SRN as built here, not every kind of sequence memory.
    - **People probably do pick up the rule, over several sessions.** The evidence rests on six
      participants and on how practice is modelled, so it needs a replication.
    - **The design limits what reaction times can show.** The rule is never broken, so its
      effect has to be inferred from gradual change, which practice and fatigue also cause. A few
      trials with the wrong tail, or a block with random tails, would measure it directly. Changing
      target positions between sessions would separate learning from pointing.
    - Trying three network sizes and five learning rates did not change the comparison with people.
      The network's size and starting weights were not fitted to them. Learning rates were, but
      only on participants other than the one being scored.

    **References.** Elman (1990), *Finding structure in time*. Gómez (2002), *Variability and
    detection of invariant structure*. Franco & Destrebecqz (2012), *Chunking or not chunking? How do
    we find words in artificial language learning?*
    """)
    return


if __name__ == "__main__":
    app.run()
