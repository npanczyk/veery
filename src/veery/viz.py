import matplotlib.pyplot as plt
import numpy as np
from veery.accessories import percent_diff, robustness
from pathlib import Path

# Times New Roman with black text and axes, for every figure in the paper
PAPER_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.titlecolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "xtick.labelcolor": "black",
    "ytick.labelcolor": "black",
    "legend.labelcolor": "black",
}


def use_paper_style():
    """Applies PAPER_STYLE to every figure made after the call."""
    plt.rcParams.update(PAPER_STYLE)


use_paper_style()


def plot_rollouts(histories, results, save_dir=None, ylabel="Actual Value"):
    """Plots actual (true) value vs time for a set of rollouts, colored green (pass) or red (fail).

    Args:
        histories (list[pd.DataFrame]): rollout histories, each with 'Time' and 'Actual'
        results (np.ndarray[bool]): pass/fail per history, same order and length as histories
        save_dir (str, opt): path to the folder in which to save the file. Defaults to None and doesn't save figure.
        ylabel (str, opt): y-axis label text. Defaults to "Actual Value" without units.

    Returns:
        matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for history, passed in zip(histories, results):
        color = "green" if passed else "red"
        linewidth = 0.8 if passed else 1.5
        ax.plot(
            history["Time"],
            history["Actual"],
            color=color,
            alpha=0.5,
            linewidth=linewidth,
        )

    ax.set_xlabel("Time, [s]")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Failures: {len(results) - results.sum()}/{len(results)}")
    fig.tight_layout()
    if save_dir:
        Path(save_dir).mkdir(exist_ok=True)
        plt.savefig(f"{save_dir}/rollouts.png", dpi=300)

    return fig


def plot_overlapping_rollouts(
    histories_list,
    results_list,
    sigmas,
    colors,
    threshold=0.03,
    save_dir=None,
    ylabel="Value of Interest",
):
    """Plots power vs time for a set of rollouts, colored green (pass) or red (fail).

    Args:
        histories_list (list[pd.DataFrame]): list of dataframes containing rollout histories, each with 'Time' ,'Desired' and 'Actual'
        results_list (np.ndarray[bool]): pass/fail per history, same order and length as histories
        sigmas (list): standard deviations for the disturbance distribution
        colors (list): list of matplotlib colors the same length as sigmas
        threshold (float): percent error tolerance for any given timestep
        save_dir (str, opt): file path for location to save the file. Defaults to None and doesn't save the file.
        ylabel (str): the name of the output variable used in the spec calculation. Note: this is directly used for the y-axis label, format accordingly.

    Returns:
        matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    desired = histories_list[0][0]["Desired"]
    time = histories_list[0][0]["Time"]
    # ax.plot(history["time"], desired, "k--", label="Prescribed Power Profile")
    if threshold is not None:
        ax.fill_between(
            time,
            desired * (1 - threshold),
            desired * (1 + threshold),
            color="green",
            alpha=0.15,
            label="Specification Region",
        )

    for histories, results, sig, color in zip(
        histories_list, results_list, sigmas, colors
    ):
        failures = len(results) - results.sum()

        for i, history in enumerate(histories):
            color = color
            if i == 0:
                ax.plot(
                    history["Time"],
                    history["Actual"],
                    color=color,
                    alpha=0.5,
                    linewidth=0.8,
                    label=r"$\sigma=$" + f"{sig}, Failures={failures}/{len(results)}",
                )
            else:
                ax.plot(
                    history["Time"],
                    history["Actual"],
                    color=color,
                    alpha=0.5,
                    linewidth=0.8,
                )

    ax.set_xlabel("Time, [s]")
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.tight_layout()
    if save_dir:
        Path(save_dir).mkdir(exist_ok=True)
        plt.savefig(f"{save_dir}/overlapping_rollouts.png", dpi=400)

    return fig


def plot_tree(
    tree,
    spec_var,
    profile=None,
    threshold=None,
    percent=True,
    save_path=None,
    ylabel="Value of Interest",
    profile_label="Desired Profile",
):
    """Plots every MCTS tree edge as the specification variable vs time. Edges on failing paths are red, and edges with more visits are drawn thicker and darker.

    Args:
        tree (list[Node]): all nodes in the MCTS tree; tree[0] is the root
        spec_var (str or callable): the variable used in the specification. A str is looked up as a top-level key of each node's snapshot (e.g. "_p" for Holos). A callable takes a snapshot and returns the value (e.g. lambda s: s["state"]["theta"] for the inverted pendulum).
        profile (callable, opt): desired value as a function of time. Defaults to None and doesn't plot the profile.
        threshold (float, opt): deviation from the profile allowed by the spec, drawn as a band around the profile. Only used if profile is given. Defaults to None.
        percent (bool, opt): True if threshold is a fractional deviation from the profile, False if it is a flat value (same meaning as in check_spec). Defaults to True.
        save_path (str, opt): file path for the saved figure. Defaults to None and doesn't save the figure.
        ylabel (str, opt): y-axis label text. Defaults to "Value of Interest".
        profile_label (str, opt): legend label for the profile line. Defaults to "Desired Profile".

    Returns:
        tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
    """
    get_value = spec_var if callable(spec_var) else (lambda snap: snap[spec_var])

    fig, ax = plt.subplots(figsize=(10, 5))
    max_n = max(n.N for n in tree)
    for node in tree:
        if node.parent is None:
            continue
        w = node.N / max_n  # visit share, 0-1
        ax.plot(
            [node.parent.state["time"], node.state["time"]],
            [get_value(node.parent.state), get_value(node.state)],
            color="red" if node.path_rho < 0 else "tab:blue",
            alpha=0.3 + 0.7 * w,
            linewidth=0.5 + 2.5 * w,
            marker=".",
        )
    if profile is not None:
        t_max = max(n.state["time"] for n in tree)
        ts = np.linspace(0, t_max, 200)
        desired = np.array([float(profile(t)) for t in ts])
        ax.plot(ts, desired, "k--", label=profile_label)
        if threshold is not None:
            # a relative band collapses to zero width when the profile is 0 (e.g. an upright pendulum)
            half_width = desired * threshold if percent else threshold
            ax.fill_between(
                ts,
                desired - half_width,
                desired + half_width,
                color="green",
                alpha=0.15,
                label="Specification Region",
            )
        ax.legend()
    ax.set_xlabel("Time, [s]")
    ax.set_ylabel(ylabel)
    # ax.set_title(f"MCTS tree ({len(tree)} nodes)")
    if save_path:
        fig.savefig(save_path, dpi=400, bbox_inches="tight")
    return fig, ax


def plot_tree_structure(tree, save_path=None):
    """Plots the MCTS tree topology vs time, independent of the problem. Node size is the visit count, color is Q, and failing nodes are marked with a red x.

    Args:
        tree (list[Node]): all nodes in the MCTS tree; tree[0] is the root
        save_path (str, opt): file path for the saved figure. Defaults to None and doesn't save the figure.

    Returns:
        tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
    """
    # y layout: leaves get consecutive rows, parents sit at the mean of their children
    # (iterative post-order, since episode depth can exceed Python's recursion limit)
    y, slot = {}, 0
    stack = [(tree[0], False)]
    while stack:
        node, visited = stack.pop()
        if node.children and not visited:
            stack.append((node, True))
            stack.extend((c, False) for c in reversed(node.children))
        elif node.children:
            y[node] = np.mean([y[c] for c in node.children])
        else:
            y[node] = slot
            slot += 1

    fig, ax = plt.subplots(figsize=(10, 16))
    for n in tree:
        if n.parent is not None:
            ax.plot(
                [n.parent.state["time"], n.state["time"]],
                [y[n.parent], y[n]],
                color="lightgray",
                linewidth=0.8,
                zorder=1,
            )

    max_n = max(n.N for n in tree)
    sc = ax.scatter(
        [n.state["time"] for n in tree],
        [y[n] for n in tree],
        s=[15 + 200 * n.N / max_n for n in tree],
        c=[n.Q for n in tree],
        cmap="RdYlGn",
        zorder=2,
    )
    failed = [n for n in tree if n.parent is not None and n.path_rho < 0]
    if failed:
        ax.scatter(
            [n.state["time"] for n in failed],
            [y[n] for n in failed],
            marker="x",
            color="red",
            s=40,
            zorder=3,
            label="Failure",
        )
        ax.legend()

    fig.colorbar(sc, label="Q")
    ax.set_xlabel("Time, [s]")
    ax.set_yticks([])
    # ax.set_title(f"MCTS structure ({len(tree)} nodes)")
    if save_path:
        fig.savefig(save_path, dpi=400, bbox_inches="tight")
    return fig, ax


def plot_tree_diagram(tree, max_depth=None, decimals=2, save_path=None):
    """Draws a small MCTS tree as a top-down node-link diagram, with N and Q written in each node. Failing nodes are shaded red and dead (terminal or exhausted) nodes are shaded gray. Meant for small trees; use plot_tree_structure for large ones.

    Args:
        tree (list[Node] or Node): all nodes in the MCTS tree with the root at tree[0], or the node to draw the (sub)tree from
        max_depth (int, opt): deepest level to draw, relative to the root. Nodes with hidden children are marked with "+k". Defaults to None and draws the whole tree.
        decimals (int, opt): number of decimals shown for Q. Defaults to 2.
        save_path (str, opt): file path for the saved figure. Defaults to None and doesn't save the figure.

    Returns:
        tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
    """
    root = tree[0] if isinstance(tree, list) else tree

    def shown_children(node, depth):
        if max_depth is not None and depth >= max_depth:
            return []
        return node.children

    # x layout: leaves get consecutive slots, parents sit at the mean of their children
    # (iterative post-order, since episode depth can exceed Python's recursion limit)
    x, depth_of, slot = {}, {root: 0}, 0
    stack = [(root, False)]
    while stack:
        node, visited = stack.pop()
        kids = shown_children(node, depth_of[node])
        if kids and not visited:
            stack.append((node, True))
            for c in reversed(kids):
                depth_of[c] = depth_of[node] + 1
                stack.append((c, False))
        elif kids:
            x[node] = np.mean([x[c] for c in kids])
        else:
            x[node] = slot
            slot += 1

    n_levels = max(depth_of.values()) + 1
    fig, ax = plt.subplots(figsize=(max(4, 1.3 * slot), max(3, 1.3 * n_levels)))

    for node in x:
        for c in shown_children(node, depth_of[node]):
            ax.plot(
                [x[node], x[c]],
                [-depth_of[node], -depth_of[c]],
                color="gray",
                linewidth=1,
                zorder=1,
            )

    for node in x:
        if node.parent is not None and node.path_rho < 0:
            face = "mistyrose"
        elif node.dead:
            face = "lightgray"
        else:
            face = "white"
        ax.text(
            x[node],
            -depth_of[node],
            f"N={node.N}\nQ={node.Q:.{decimals}f}",
            ha="center",
            va="center",
            fontsize=8,
            bbox=dict(boxstyle="round", facecolor=face, edgecolor="black"),
            zorder=2,
        )
        hidden = len(node.children) - len(shown_children(node, depth_of[node]))
        if hidden:
            ax.text(
                x[node],
                -depth_of[node] - 0.32,
                f"+{hidden}",
                ha="center",
                va="center",
                fontsize=7,
                color="gray",
            )

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=f, edgecolor="black", label=l)
        for f, l in [("mistyrose", "Failure"), ("lightgray", "Dead")]
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8)
    ax.set_xlim(-0.75, slot - 0.25)
    ax.set_ylim(-n_levels + 0.4, 0.6)
    ax.axis("off")
    if save_path:
        fig.savefig(save_path, dpi=400, bbox_inches="tight")
    return fig, ax


def plot_robustness(history, threshold=0.03, time=None, ax=None, save_dir=None):
    """Plot absolute percent power deviation for one rollout with spec bound and rho arrow."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    t = history.index if time is None else time

    rho_gen = robustness(
        actual=list(history["Actual"]),
        desired=list(history["Desired"]),
        threshold=threshold,
    )

    pct_dev = percent_diff(history["Actual"], history["Desired"])

    # robustness: smallest margin to the spec (unclipped, so violations show as negative)
    margins = threshold - pct_dev
    i = np.argmin(margins)
    rho = margins[i]

    print(f"rho from robustness calc: {rho_gen}, rho from built-in: {rho}")

    ax.plot(t, pct_dev)
    ax.axhline(threshold, color="r", linestyle="-")
    ymax = max(threshold * 1.5, pct_dev.max() * 1.1)
    ax.axhspan(threshold, ymax, color="r", alpha=0.2)
    ax.set_ylim(top=ymax)

    # arrow from spec line to the worst-case point
    ax.annotate(
        "",
        xy=(t[i], pct_dev[i]),
        xytext=(t[i], threshold),
        arrowprops=dict(arrowstyle="->", color="k", lw=1.5, shrinkA=0, shrinkB=0),
    )
    ax.text(t[i], (threshold + pct_dev[i]) / 2, r"$\rho$ ", ha="right", va="center")

    ax.set_xlabel("Time, [s]")
    ax.set_ylabel("Fractional Power Deviation, [-]")
    if save_dir:
        plt.savefig(f"{save_dir}/robustness.png", dpi=400, bbox_inches="tight")

    return ax
