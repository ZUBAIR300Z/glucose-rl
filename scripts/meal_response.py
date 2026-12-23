"""
Does the agent anticipate meals? Average insulin dose and glucose, aligned to
the start of each (unannounced) meal.

Runs a residual agent and its base controller alone over the held-out test
days, finds every meal the simulator serves, and averages the dose and the
blood glucose in a window around each meal's start. A controller that only
*reacts* raises its dose after glucose is already high; one that anticipates
raises it earlier, so the two dose curves separate in the first hour.

Several --model paths are combined as a median-action ensemble. The agent is
never told that a meal is coming: the alignment is done afterwards, from the
simulator's meal log.

Run from the project root:
    python scripts/meal_response.py --model models/pooled/v3-res-gri/best_seed{0,1,2,3}/best_model \\
        --out docs/meal_response.png
    python scripts/meal_response.py --model A/best_model --also B/best_model --label-also "no meal features"
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from diabetes_rl.algos import RECURRENT, PolicyRunner, load_model
from diabetes_rl.cohorts import train_val_test_split
from diabetes_rl.config import env_kwargs, find_run_config
from diabetes_rl.envs import STEPS_PER_DAY
from diabetes_rl.wrappers import make_glucose_env

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# validated categorical slots 1-2-3 (dataviz reference palette) + recessive ink
BASE_C, AGENT_C, ALSO_C = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PRE_MIN, POST_MIN, STEP_MIN = 60, 240, 3


def run_day(cfg, patient, seed, runners=None):
    """One test day; ``runners=None`` -> zero correction (= the base controller)."""
    env = make_glucose_env(env_id=f"simglucose/meal-{patient.replace('#', '')}-s{seed}-{bool(runners)}-v0",
                           patient_name=patient, env_seed=seed, **env_kwargs(cfg))
    obs, info = env.reset(seed=seed)
    for r in runners or []:
        r.reset()
    rec = {k: [] for k in ("bg", "dose_mult", "meal")}
    for _ in range(STEPS_PER_DAY):
        a = (np.median(np.stack([r.act(obs) for r in runners]), axis=0) if runners
             else np.zeros(1, np.float32))
        obs, _, term, trunc, info = env.step(a)
        rec["bg"].append(float(info["bg"]))
        rec["dose_mult"].append(float(info["dose_mult"]))
        rec["meal"].append(float(info.get("meal", 0.0)))
        if term or trunc:
            break
    env.close()
    return {k: np.asarray(v) for k, v in rec.items()}


def meal_windows(day):
    """Index of each meal's first step (carbs start arriving)."""
    meal = day["meal"] > 0
    return [i for i in range(len(meal)) if meal[i] and (i == 0 or not meal[i - 1])]


def align(days, key, starts_per_day, limits):
    """Mean +/- sem of ``key`` in a window around every meal start.

    ``limits`` is the usable length of each day across ALL controllers being
    compared, so every curve averages exactly the same meals even when one
    controller's day ends early.
    """
    pre, post = PRE_MIN // STEP_MIN, POST_MIN // STEP_MIN
    rows = []
    for day, starts, limit in zip(days, starts_per_day, limits):
        for s in starts:
            lo, hi = s - pre, s + post
            if lo < 0 or hi > limit:
                continue
            rows.append(day[key][lo:hi])
    if not rows:
        return None, None, 0
    a = np.stack(rows)
    return a.mean(0), a.std(0) / np.sqrt(len(a)), len(a)


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(60))


def load_runners(paths):
    cfg = find_run_config(paths[0])
    return cfg, [PolicyRunner(load_model(cfg["algo"], p), recurrent=cfg["algo"] in RECURRENT)
                 for p in paths]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", nargs="+", required=True, help="the agent (several paths -> median ensemble)")
    p.add_argument("--also", nargs="+", default=None, help="a second agent to overlay, for comparison")
    p.add_argument("--label", default="Agent")
    p.add_argument("--label-also", default="Agent B")
    p.add_argument("--patients", nargs="+", default=None, help="default: the 6 held-out test patients")
    p.add_argument("--seeds", type=int, default=5, help="days per patient")
    p.add_argument("--out", default=os.path.join(ROOT, "results", "meal_response.png"))
    args = p.parse_args()

    cfg, runners = load_runners(args.model)
    cfg_b, runners_b = load_runners(args.also) if args.also else (None, None)
    patients = args.patients or train_val_test_split(2, 1, seed=0)[2]

    base_days, agent_days, also_days, starts = [], [], [], []
    for pt in patients:
        for s in range(args.seeds):
            base = run_day(cfg, pt, s)
            base_days.append(base)
            starts.append(meal_windows(base))
            agent_days.append(run_day(cfg, pt, s, runners))
            if runners_b:
                also_days.append(run_day(cfg_b, pt, s, runners_b))
            print(f"  {pt:>15} day {s}: {len(starts[-1])} meals", flush=True)
    series = [(base_days, BASE_C, "Tuned PID (base)"), (agent_days, AGENT_C, args.label)]
    if runners_b:
        series.append((also_days, ALSO_C, args.label_also))
    # a meal counts only if every controller simulated the whole window
    limits = [min(len(d[i]["bg"]) for d, _c, _l in series) for i in range(len(base_days))]
    pre, post = PRE_MIN // STEP_MIN, POST_MIN // STEP_MIN
    n_meals = sum(sum(1 for s in st if s - pre >= 0 and s + post <= lim)
                  for st, lim in zip(starts, limits))
    print(f"\n{len(base_days)} days, {n_meals} meals with a full window in every controller")

    t = np.arange(-PRE_MIN, POST_MIN, STEP_MIN)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.3), facecolor=SURFACE)
    style(a1, "a) Insulin dose around the start of an unannounced meal")
    style(a2, "b) Blood glucose around the same meals")
    for days, color, label in series:
        for ax, key in ((a1, "dose_mult"), (a2, "bg")):
            mean, sem, n = align(days, key, starts, limits)
            if mean is None:
                continue
            ax.plot(t, mean, color=color, lw=2, label=f"{label}" + (f" (n={n})" if ax is a1 else ""))
            ax.fill_between(t, mean - sem, mean + sem, color=color, alpha=0.18, linewidth=0)
    a1.set_ylabel("dose (x prescribed basal rate)")
    a2.set_ylabel("blood glucose (mg/dL)")
    a2.axhspan(70, 180, color="#e9f3ea", zorder=0)
    for ax in (a1, a2):
        ax.set_xlabel("minutes from the start of the meal")
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")
    fig.suptitle(f"Response to meals the controller is never told about "
                 f"({n_meals} meals over {len(base_days)} held-out test days; mean ± s.e.m.)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=130, facecolor=SURFACE)
    print(f"Saved: {args.out}")

    # how much earlier is the insulin delivered?
    for days, _c, label in series:
        mean, _s, _n = align(days, "dose_mult", starts, limits)
        if mean is None:
            continue
        post = mean[PRE_MIN // STEP_MIN:]
        first_hour = post[:60 // STEP_MIN].sum() * STEP_MIN
        total = post.sum() * STEP_MIN
        print(f"{label:<28} insulin in the first hour after the meal: {first_hour:6.1f} basal-minutes "
              f"({100 * first_hour / total:4.1f}% of the 4 h total {total:.0f})")


if __name__ == "__main__":
    main()
