<div align="center">

# GlucoRL — Reinforcement Learning for Automated Insulin Dosing

**A deep reinforcement learning agent that learns to dose insulin to
keep blood glucose in a safe range, trained on the FDA-accepted
UVA/Padova Type-1 Diabetes simulator.**

![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12-ee4c2c.svg)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9-brightgreen.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

</div>

------------------------------------------------------------------------

> This project does **not** cure diabetes —
> a cure is a biological problem. It builds an **automated
> glucose-control / insulin-dosing** controller (an "artificial
> pancreas" policy), a real and active research area where reinforcement
> learning genuinely applies. The goal is to maximize **Time in Range**
> (70–180 mg/dL) while avoiding dangerous hypoglycemia.

## Table of Contents

-   [Key Results](#key-results)
-   [Why This Problem Is Hard](#why-this-problem-is-hard)
-   [Problem Formulation (MDP)](#problem-formulation-mdp)
-   [Approach](#approach)
-   [Case Study: Diagnosing & Fixing a Failed
    Agent](#case-study-diagnosing--fixing-a-failed-agent)
-   [Project Structure](#project-structure)
-   [Installation](#installation)
-   [Reproducing the Results](#reproducing-the-results)
-   [Roadmap](#roadmap)
-   [References & Acknowledgements](#references--acknowledgements)
-   [License](#license)

## Key Results

> **Latest: residual RL beats the tuned classical controller.** An RL agent
> that learns bounded corrections on top of the tuned, patient-scaled PID
> (residual SAC), trained on a reward equal to the clinical **Glycemia Risk
> Index**, beats that PID on every glycemic metric over 120 held-out
> patient-days, using CGM only: **78.2% vs 75.6% time in range, 1.8% vs 2.7%
> time below 70, 0.5% vs 0.8% below 54, GRI 27.4 vs 31.2** (5-seed
> ensemble; all paired p ≤ 0.02). The reward is the bigger lever: plain SAC
> on the same GRI reward already matches the PID's time in range with fewer
> lows, and the residual structure adds about 2 TIR points on top. No age
> group pays for it, unlike with a
> TIR-only reward; it does crash one more of the 120 days (hyperglycemia in
> the same child as the PID's 8 crashes). With announced meals, the same
> idea on top of basal-bolus keeps its time in range while halving its
> hypoglycemia. See [v2](#v2-review-fixes-and-a-redesigned-agent),
> [Residual RL](#residual-rl-on-top-of-the-tuned-pid) and the
> [120-day test](#v2-review-fixes-and-a-redesigned-agent). The sections below
> keep the original study as it was reported.

### Headline: multi-patient generalization study

The trustworthy result. Trained on **24 patients**, evaluated on **6
held-out (never-seen) patients**, across **3 independent training seeds** ×
5 random meal scenarios each — 90 simulated evaluation days per controller.

| Controller | Time in Range ↑ | Time Below Range (hypo) ↓ | Survived |
|----|----|----|----|
| Random insulin | 54.6% | 44.6% | 0% |
| **PID baseline** | 54.5% ± 15.3 | **11.2%** | **73%** |
| **GlucoRL (pooled SAC)** | 55.3% ± 16.0 | 23.0% | 57% |

![Multi-seed generalization study](docs/study_results.png)

**Honest finding: GlucoRL does *not* beat the PID.** It *ties* on
Time-in-Range (55% vs 54% — well inside the ±16 variance) and is **worse on
safety**: roughly double the hypoglycemia (23% vs 11%) and more crashes
(57% vs 73% survival).

The dominant effect is **training-seed variance**:

| SAC training seed | Time in Range | Hypo (TBR) | Survived |
|----|----|----|----|
| seed 0 | 62.6% | 5.8% | 90% |
| seed 1 | 52.1% | 32.5% | 47% |
| seed 2 | 51.2% | 30.9% | 33% |

One seed produced a genuinely good, *safe* controller; two produced unsafe
ones. **Seed 0 alone would have supported a confident "SAC beats PID and is
safer" claim — and that claim would have been wrong.** Reporting all three
is the point. Making the good seed *reproducible* (variance reduction + a
stronger hypoglycemia penalty) is the next piece of work.

> **Caveat found in a later review.** In this study each seed's "best"
> checkpoint was chosen by evaluating on the *same* 6 held-out patients that
> are reported above, so the SAC numbers are optimistically biased (mild
> test-set leakage). `train_pooled.py` now selects on 3 separate validation
> patients and keeps the test set identical, so new runs are directly
> comparable — see [v2](#v2-review-fixes-and-a-redesigned-agent).

### Reference baselines (no learning, same 6 held-out patients × 5 days)

| Controller | Information used | Time in Range ↑ | TBR <70 ↓ | TBR <54 ↓ | Survived |
|----|----|----|----|----|----|
| PID (repo) | CGM | 54.5% ± 15.2 | 11.2% | 8.0% | 73% |
| **PID scaled to basal, tuned** | CGM + prescribed basal | **76.1%** ± 11.8 | **2.1%** | **0.3%** | 90% |
| Prescribed basal only | prescribed basal, open loop | 46.3% ± 20.9 | 0.0% | 0.0% | 70% |
| Basal-bolus | basal + **announced meals** (CR/CF) | 79.7% ± 16.8 | 5.7% | 1.7% | 97% |

The PID's hypoglycemia is self-inflicted: simply delivering the prescribed
basal rate never goes low. Most of it comes from three insulin-sensitive
patients (child#009 27%, adolescent#007 19%, adolescent#010 18% TBR) receiving
the *same* gains and the same absolute dose range as everyone else. The
basal-bolus row knows meal sizes the agent never sees, so it is a ceiling for
"standard of care", not a like-for-like rival.

**A classical controller that scales its doses to each patient's prescribed
basal rate** (`BasalPIDController`, gains tuned on the 21 *training* patients
only, `scripts/tune_pid.py`) gets within 4 points of that ceiling without
knowing about meals, with less hypoglycemia, and meets the consensus targets
for TIR (> 70%), TBR (< 4%) and TBR < 54 (< 1%). **This, not the original
PID, is the bar an RL agent has to clear.** (Its 3 crashes, like all of the
basal-only controller's, are BG > 600 mg/dL: uncovered meals, not lows.)

**A safety shield alone does not fix this.** Putting the predictive
low-glucose-suspend shield (`--shield`) in front of the PID barely moves its
hypoglycemia (TBR 11.2% → 11.0%, TBR < 54 8.0% → 7.4%; survival 73% → 80%),
even though it suspends insulin for ~3.7 h a day. The lows are caused by
insulin delivered *hours earlier*, which a last-moment suspend cannot recall.
Safety has to come from dosing decisions that account for insulin on board,
which is why the v2 agent observes it explicitly.

### The development story (why the single-patient number is misleading)

Trained *and* evaluated on **one** patient (`adolescent#001`), GlucoRL looks
excellent — which is precisely the trap this project documents:

| Controller | Time in Range ↑ | Time Below Range (hypo) ↓ | Survived |
|----|----|----|----|
| Random insulin | 57.6% ± 1.6 | 42.4% | 0% |
| PID baseline | 84.0% ± 3.5 | 0.0% | 100% |
| SAC — naive `[0,30]` action space *(failed)* | 53.3% ± 17.1 | 46.7% | 0% |
| GlucoRL (SAC, corrected) | **92.3% ± 4.2** | 6.2% ± 5.2 | 100% |

92% Time-in-Range on the training patient — but it **overfits**, and 6.2%
time-below-range already exceeds the clinical safety target (**\<4%**). Each
step of the progression *single patient → held-out patients → multiple
seeds* strips away more of the illusion. **Only the last row of that
progression is trustworthy**, and it is reported above.

## Why This Problem Is Hard

Blood glucose is a delayed, noisy, and **asymmetric** control problem:

-   **Delayed effect.** Injected insulin keeps lowering glucose for
    hours, so a dose now can cause a dangerous low much later — a hard
    credit-assignment problem.
-   **Asymmetric risk.** Hypoglycemia (low) can cause seizures within
    minutes; hyperglycemia (high) is mostly a long-term harm. A good
    controller must treat lows as far worse than highs.
-   **Partial observability.** A single glucose reading doesn't reveal
    whether glucose is rising or falling — the controller needs the
    *trend*.
-   **Sensor noise.** The agent sees a noisy CGM signal, not the true
    blood glucose.

## Problem Formulation (MDP)

| Element | Definition |
|----|----|
| **State** | Last 4 CGM readings + last 4 insulin doses (8-dim), exposing glucose *trend* and *insulin-on-board* |
| **Action** | Basal insulin rate, continuous, in a clinically-scaled range `[0, 0.1]` U |
| **Reward** | Negative Magni glycemic risk (asymmetric — penalizes lows much harder than highs), with a terminal penalty for crashing the patient |
| **Transition** | The simglucose UVA/Padova physiological ODE model |
| **Discount** | γ = 0.99 (≈ 5-hour effective planning horizon) |

## Approach

**Environment.** [simglucose](https://github.com/jxx123/simglucose), an
open-source implementation of the FDA-accepted UVA/Padova T1D simulator,
wrapped as a Gymnasium environment.

**State engineering** (`diabetes_rl/wrappers.py`). A
`GlucoseTrendWrapper` stacks recent glucose and insulin history so the
agent can perceive trend and insulin-on-board — the single most
important feature-engineering step.

**Reward design** (`diabetes_rl/rewards.py`). An asymmetric reward
(Magni risk and an interpretable piecewise variant) that encodes the
clinical priority: *never go low*.

**Algorithm.** [Soft Actor-Critic
(SAC)](https://arxiv.org/abs/1801.01290) — an off-policy,
continuous-control actor-critic method — via Stable-Baselines3. Insulin
dosing is continuous, which rules out value-only methods like DQN.

**From-scratch implementation** (`diabetes_rl/sac_scratch.py`). SAC is
*also* implemented from scratch in PyTorch (squashed-Gaussian policy,
twin critics, automatic entropy tuning, polyak target updates) to
demonstrate understanding of the algorithm internals rather than just
library usage. *(A head-to-head validation that it matches the
Stable-Baselines3 version is planned — see Roadmap; not yet run.)*

**Baseline.** A correction-only PID controller
(`diabetes_rl/baselines.py`) that observes the same CGM signal as the
agent, for a fair head-to-head comparison. Prescribed-basal and
meal-announced basal-bolus references were added in v2.

**More algorithms (v2).** TD3, TQC, CrossQ, PPO and RecurrentPPO via
`--algo`; see [v2](#v2-review-fixes-and-a-redesigned-agent).

## Case Study: Diagnosing & Fixing a Failed Agent

A first SAC run trained for **500,000 steps and failed completely** —
53% Time-in-Range and a crashed patient on every episode, *worse than
random*.

**Diagnosis.** Inspecting the chosen doses revealed the agent was
delivering **15–21 units** of insulin where the PID used **\~0.01** — an
overdose of \~1,000×. Root cause: the pump's action space `[0, 30]` is
enormous relative to a useful basal dose (\~0.01–0.05 U), so the safe
region was \~0.03% of the action space — effectively unfindable — and
SAC's neutral output (the midpoint, 15 U) was already a catastrophic
overdose.

**Fix.** Rescaling the action space to a clinically-sane `[0, 0.1]` U.
The agent immediately went from crashing the patient in \~1.2 hours to
surviving the full day.

This before/after is documented with figures in [`docs/`](docs/) and is,
deliberately, part of the project's story: identifying *why* a model
fails is as important as training one that works.

## v2: review fixes and a redesigned agent

A code review of the pipeline found problems that bias the numbers above, and
a root cause for the hypoglycemia / seed variance that a different algorithm
alone would not fix. Methodology fixes are on by default; everything that
would change the original setup is **opt-in** (`--env-version v2`, `--algo`,
`--shield`), so the v1 results stay reproducible.

> **Status:** 83 training runs completed: the 21 runs of the first v2 study,
> seed 4 of v2-SAC and of the 8x-cap variant, 3 plain-SAC runs with the GRI
> reward, 33 residual-RL runs, and 24 runs of the three attempts to beat the
> best model described below (4 more were stopped as failed; RecurrentPPO
> seed 2 and CrossQ were not run). All models were trained and scored with
> the code in this repository.

### Results: held-out test patients (6 patients × 5 days)

Every model is the checkpoint chosen on the 3 **validation** patients, scored
on the 6 untouched test patients over the same 30 simulated days as the
baselines. 500k training steps per seed. "Ensemble" = median dose of all
seeds of a configuration.

![v2 study comparison](docs/study_comparison.png)

| Controller | Seeds | Time in Range ↑ | TBR <70 ↓ | TBR <54 ↓ | GRI ↓ | Survived | vs tuned basal PID (TIR, paired) |
|----|----|----|----|----|----|----|----|
| PID (repo) | – | 54.5% | 11.2% | 8.0% | 68 | 73% | –21.6 |
| **PID scaled to basal, tuned** | – | **76.1%** | 2.1% | 0.3% | 30 | 90% | – |
| Basal-bolus, meals announced (reference) | – | 79.7% | 5.7% | 1.7% | 32 | 97% | +3.6 |
| SAC, v1 env (original setup) | 5 | 53.8% ± 1.3 | 25.6% ± 7.2 | 19.4% | 79 | 38% | –22.3 (p < 0.001) |
| SAC, v2 env | 5 | 71.1% ± 2.0 | 0.9% ± 0.6 | 0.0% | 32 | 87% | –4.9 (p = 0.002) |
| ↳ ensemble of the 5 seeds | – | 71.7% | 1.0% | 0.0% | 32 | 90% | –4.4 (p = 0.004) |
| SAC, v2 env, dose cap 8× basal | 5 | 72.3% ± 1.4 | 1.0% ± 0.6 | 0.2% | 31 | 89% | –3.7 (p = 0.007) |
| SAC, v2 env, 8× cap, **GRI reward** | 3 | 76.7% ± 0.4 | 0.9% ± 0.4 | 0.1% | 27 | 91% | +0.7 (p = 0.37) |
| ↳ ensemble of the 3 seeds | – | 76.2% | 1.1% | 0.3% | 28 | 93% | +0.1 (p = 0.38) |
| TQC, v2 env | 3 | 67.9% ± 1.0 | 0.5% ± 0.6 | 0.0% | 35 | 84% | –8.2 (p < 0.001) |
| PPO, v2 env | 3 | 67.2% ± 2.4 | 0.5% ± 0.3 | 0.0% | 36 | 83% | –8.9 (p < 0.001) |
| RecurrentPPO, v2 env | 2 | 65.9% ± 8.5 | 2.5% ± 2.1 | 0.6% | 42 | 87% | –10.2 (p < 0.001) |
| Residual SAC on the tuned PID (`--residual 0.5`) | 5 | 76.0% ± 1.2 | 1.1% ± 0.3 | 0.4% | 28 | 91% | –0.1 (p = 0.48) |
| ↳ ensemble of the 5 seeds | – | 76.1% | 1.0% | 0.3% | 28 | 90% | +0.0 (p = 0.35) |
| Residual SAC, scale 1.0 (ablation) | 3 | 74.7% ± 1.2 | 0.8% ± 0.1 | 0.3% | 29 | 90% | –1.4 (p = 0.041) |
| Residual SAC, zone reward (ablation) | 4 | 77.5% ± 0.8 | 2.5% ± 0.5 | 0.8% | 29 | 92% | **+1.4 (p = 0.001)** |
| ↳ ensemble of the 4 seeds | – | 77.8% | 2.2% | 0.9% | 28 | 93% | +1.7 |
| Residual PPO on the tuned PID (ablation) | 3 | 72.4% ± 1.1 | 1.1% ± 0.2 | 0.2% | 32 | 84% | –3.7 (p = 0.002) |
| **Residual SAC, GRI reward** | 5 | **77.7% ± 0.6** | **1.5% ± 0.8** | 0.3% | **27** | 91% | **+1.7 (p = 0.027)** |
| ↳ ensemble of the 5 seeds | – | **78.4%** | **1.1%** | 0.2% | **26** | 90% | **+2.4 (p = 0.008)** |

GRI = Glycemia Risk Index (0–100, a composite of time low and time high;
lower is better).

1. **The environment redesign fixes the overdosing.** Same algorithm (SAC),
   hyperparameters and budget: hypoglycemia drops from **25.6% to 0.9%** of
   the day and time in range rises **53.8% → 71.1%**. All 5 v2 seeds meet
   the < 4% hypoglycemia target; none of the 5 v1 seeds does. Against the
   original PID, v2-SAC gains +16.6 TIR points with 10.3 points less
   hypoglycemia (paired Wilcoxon over the 30 days, both p < 0.001).
2. **With leakage-free checkpoint selection, no v1 seed reproduces the
   original "good" seed 0** (62.6% TIR / 5.8% TBR); all five overdose (TBR
   11.6–31.6%). That seed's checkpoint had been picked on the test patients,
   so part of its apparent safety was likely a selection effect (the training
   set, 21 vs 24 patients, and random streams also differ).
3. **The algorithm matters far less than the environment.** SAC, TQC and PPO
   on v2 all land at 67–72% TIR with ≤ 1% hypoglycemia; TQC and PPO are more
   conservative (more time high). RecurrentPPO's two seeds disagree by 17 TIR
   points (57% vs 74%), the least reliable at this training budget.
4. **With the Magni reward, RL learned from scratch does not beat a
   well-tuned classical controller.** The best plain agents are 4–5 TIR
   points below the basal-scaled PID tuned on training patients, at similar
   or lower hypoglycemia. Raising the dose cap from 5× to 8× basal (the
   PID's cap) adds only +1.2 points: the cap was not the main gap. The
   reward was (finding 8).
5. **Seed ensembles help a little; a safety shield helps only unsafe
   controllers.** Median-dose ensembles match or slightly beat the average
   seed. The shield cuts v1-SAC's severe hypoglycemia from 22.0% to 11.7% and
   doubles its survival (33% → 68%), but leaves 21% TBR; on v2 agents it
   changes almost nothing.
6. **Residual RL closes the gap.** Letting SAC learn bounded corrections on
   top of the tuned PID (instead of the whole controller) is the first RL
   configuration that reaches the classical bar: 76.0% TIR vs 76.1%, with
   1.1% vs 2.1% hypoglycemia and a lower GRI (28 vs 30; the TBR and GRI
   gaps are within noise over 30 days, and over the 120-day extended test
   below it is equivalent to the PID). Against
   plain SAC on the same environment it gains **+4.9 TIR points at the same
   hypoglycemia** (p < 0.001, better on 28 of 30 days; GRI −4.4,
   p < 0.001), and its 5 seeds agree closely (± 1.2 TIR). See
   [Residual RL](#residual-rl-on-top-of-the-tuned-pid). The idea transfers
   only partly to PPO: residual PPO beats plain PPO by +5.2 TIR (p < 0.001)
   but stays 3.7 points below the PID. Its validation score was best at
   24–49k steps and only got worse afterwards: PPO's on-policy updates move
   the policy away from the PID quickly, while SAC's stay close to it.
7. **The reward sets the trade-off, and the averages hide who pays for
   it.** The Magni risk used everywhere costs as much at 70 mg/dL as at
   ~280 mg/dL, so agents trade time in range for fewer lows. With the
   repository's TIR-oriented `zone` reward the residual agent **beats the
   tuned PID on time in range**: +1.4 points (p = 0.001, higher on 23 of 30
   days), 77.5% vs 76.1%, at similar overall hypoglycemia over 30 days
   (2.5% vs 2.1%, n.s.; over 120 days the extra hypoglycemia, +0.8 points,
   is significant). By cohort the gain is all in adults (85% vs 80% TIR), while
   children get *more* hypoglycemia (6.8% vs 5.0% TBR) and severe lows rise
   to 0.8% (vs 0.3%; still under the 1% target). The Magni-reward residual
   agent is the safer controller: it brings the children under the 4%
   hypoglycemia target (3.4% vs the PID's 5.0%) while matching the PID's
   overall TIR (plain v2-SAC also keeps children under 4%, but at 5 TIR
   points less).
8. **Optimizing the clinical metric itself resolves the trade-off.** The
   Glycemia Risk Index is linear in the time spent in each glucose band
   (3.0 × very low + 2.4 × low + 1.6 × very high + 0.8 × high), so a
   per-step reward with those weights (`--reward gri`) makes the return
   exactly −GRI. Trained on it, the residual agent gets the zone reward's
   time in range (77.7% vs 77.5%) with less hypoglycemia (1.5% vs 2.5%,
   p = 0.04), beats the PID on TIR (+1.7, p = 0.03) and GRI (−2.3,
   p = 0.05) over the 30 days, and no age group pays for it (children 74%
   TIR / 4.1% TBR vs the PID's 74% / 5.0%). Over 120 days its ensemble beats
   the PID on every metric (below).
   **The reward was the main bottleneck; the residual structure adds on
   top.** Plain SAC (8× cap) trained on the same GRI reward reaches 76.7%
   TIR with 0.9% TBR, +4.4 TIR over the same SAC with the Magni reward
   (p < 0.001); over 120 days it matches the PID's time in range (+0.6,
   n.s.) with significantly fewer lows (−1.2, p = 0.001). The residual
   agent adds +1.6–2.1 TIR points and a lower GRI over plain SAC on the same
   reward (both p < 0.01 over 120 days), at slightly more hypoglycemia that
   is still below the PID's. It is the only controller here that beats the
   PID on every metric.

**What would most likely help next:** the remaining failures are
hyperglycemic crashes in one child (child#008), which every CGM-only
controller here shares. They are not a dose-cap artifact: raising the tuned
PID's cap from 8× to 12×, 16× and 24× basal *increases* child#008's crash
days (8 → 9 → 10 → 16 of 20) and its hypoglycemia, because insulin that
reacts to the rise arrives too late and then stacks. Knowing the meal is
what helps (basal-bolus crashes 3 of the same 20 days), so meal
announcement, or meal detection from the CGM rise, is the lever. Beyond that: constrained RL with a TBR < 4% limit per patient
group (finding 7 shows an averaged objective can trade one group's safety
for another's time in range), more seeds or early stopping for the more
variable hybrid, and validation beyond this one simulator.

**Extended test: 120 held-out days.** 30 days cannot resolve differences of
a point or two, so the key controllers were re-tested on 20 days per test
patient (benchmark seeds 0–19; days 5–19 were never used for anything
before), with the seed ensembles of each configuration
([`docs/extended_results/`](docs/extended_results/summary.md),
`scripts/paired_days.py`):

| Controller (120 days) | TIR ↑ | TBR <70 ↓ | TBR <54 ↓ | GRI ↓ | Survived | vs tuned PID, paired |
|----|----|----|----|----|----|----|
| PID scaled to basal, tuned | 75.6% | 2.7% | 0.8% | 31.2 | 93% | – |
| Basal-bolus, meals announced (reference) | 80.1% | 5.9% | 2.3% | 30.2 | 98% | – |
| SAC, v2 env (5-seed ensemble) | 72.1% | 1.0% | 0.1% | 31.9 | 90% | TIR –3.5, TBR –1.7 (both p < 0.001) |
| SAC, v2 env, 8× cap, GRI reward (3-seed ensemble) | 76.2% | 1.5% | 0.5% | 29.0 | 93% | TIR +0.6 (n.s.), TBR –1.2 (p = 0.001), GRI –2.2 (n.s.) |
| **Residual SAC on the PID** (5-seed ensemble) | 75.3% | 2.2% | 1.0% | 30.3 | 93% | TIR –0.3 (p = 0.02), TBR –0.6 (p = 0.13) |
| Residual SAC, zone reward (4-seed ensemble) | 77.3% | 3.5% | 1.3% | 30.7 | 94% | TIR +1.7, TBR +0.8, TBR<54 +0.5 (all p ≤ 0.001) |
| **Residual SAC, GRI reward** (5-seed ensemble) | **78.2%** | **1.8%** | **0.5%** | **27.4** | 92% | TIR **+2.6**, TBR **–0.9**, GRI **–3.8** (all p < 0.001), TBR<54 **–0.3** (p = 0.02) |
| ↳ mean of the 5 seeds | 77.6% | 2.3% | 0.7% | 28.7 | 93% | TIR +2.0, GRI –2.5 (both p < 0.001); TBR –0.5, TBR<54 –0.2 (n.s.) |
| *Meals announced:* | | | | | | *vs basal-bolus, paired* |
| Basal-bolus | 80.1% | 5.9% | 2.3% | 30.2 | 98% | – |
| **Hybrid: residual SAC on basal-bolus, zone reward** (5-seed ensemble) | **80.5%** | **3.0%** | **1.1%** | **26.1** | 95% | TIR +0.5 (n.s.), TBR **–2.9**, TBR<54 **–1.2** (both p < 0.001) |
| ↳ mean of the 5 seeds | 78.9% | 2.8% | 1.1% | 27.4 | 96% | TIR –1.1 (p = 0.02), TBR –3.1, TBR<54 –1.2 (both p < 0.001) |
| Hybrid, GRI reward (3-seed ensemble) | 79.7% | 2.8% | 1.3% | 26.4 | 96% | TIR –0.4 (n.s.), TBR –3.0 (p < 0.001), TBR<54 –1.0 (p = 0.001) |

The 120-day test confirms the ordering but tempers the 30-day numbers: the
Magni-reward residual agent is **equivalent** to the tuned PID (TIR within
0.3 points; its lower hypoglycemia is not significant), and the zone-reward
version buys +1.7 points of time in range with significantly more
hypoglycemia. Neither dominates the PID on every metric, but **the
GRI-reward ensemble does: +2.6 points of time in range, 0.9 points less
hypoglycemia, fewer severe lows and a 3.8-point lower GRI, all
significant over 120 days**. Its individual seeds beat the PID on time in
range and GRI and match it on hypoglycemia; the median-dose ensemble cuts
the lows further (TBR 2.3% → 1.8%). Every crash of both controllers is
hyperglycemia (> 600 mg/dL) in child#008: the PID crashes 8 of its 120 days,
the ensemble the same 8 plus one.

With announced meals, the hybrid residual agents (zone or GRI reward) keep
basal-bolus's time in range while **halving its hypoglycemia and severe
lows**, the only meal-announced controllers here that meet the < 4% target
(survival 95–96% vs 98%: see the child#008 caveat in the
[hybrid section](#hybrid-closed-loop-residual-rl-on-meal-announced-basal-bolus)).

Full tables, including per-cohort results and the evaluation with every
controller behind the safety shield, are in
[`docs/study_comparison.md`](docs/study_comparison.md). The raw per-day
results of every run are in [`docs/study_results/`](docs/study_results/);
`python scripts/compare_studies.py --study-dir docs/study_results`
regenerates the tables and figures from them.

### Three attempts to beat it, and what they cost

Having a controller that wins on every metric makes the next question
sharper: *what is still missing?* The answer our own numbers point at is
**anticipation**. Basal-bolus, which is told the carbs of every meal, crashes
child#008 on 3 of 20 days; every CGM-only controller crashes on 8–9 of them.
So the gap is the meal the agent cannot see coming. Three ways to close it
were tried, each on the winning recipe (residual SAC on the tuned PID, GRI
reward) and each over 4 training seeds:

1. **Meal anticipation from the CGM curve** (`--meal-features`): three extra
   observations — the change in CGM slope over the last 15 min (a meal shows
   up there before it shows up in the level), a leaky accumulator of the rise
   under way, and how recently that rise began. A unit test confirms the
   detector fires within an hour of a meal the agent is never told about.
2. **More dose authority** (`--max-multiplier 16 --base-cap 8`): the agent's
   action space reaches 16× basal while the base PID keeps the 8× cap it was
   tuned with, so the extra authority is the agent's alone.
3. **Distributional critics** (`--algo tqc`): truncated quantile critics
   curb the Q-overestimation that shows up in this task as over-dosing.

The first two were run as a 2×2, so the features and the cap can be read
apart (30 held-out test days per seed, mean over 4 seeds):

| | dose cap 8× (tuned) | dose cap 16× |
|----|----|----|
| **no meal features** | 77.9% ± 0.9 TIR, 1.7% TBR, GRI 27.6 | 79.6% ± 1.3 TIR, 2.1% TBR, GRI 26.2 |
| **meal features** | 78.8% ± 0.9 TIR, 1.2% TBR, GRI 26.0 | 76.4% ± 1.4 TIR, 3.2% TBR, GRI 30.8 |

On 30 days the wider cap looked like a win: +1.7 TIR (p = 0.001) and −1.4 GRI
(p = 0.013) against the control. **On the 120-day test it reverses.**

| 120 days, seed ensembles | TIR ↑ | TBR <70 ↓ | TBR <54 ↓ | GRI ↓ | Survived | vs the control, paired |
|----|----|----|----|----|----|----|
| **Control** (the current best recipe) | 78.4% | **1.9%** | **0.4%** | **27.4** | 92% | – |
| + meal features | 78.6% | 2.3% | 0.7% | 28.0 | 93% | TIR +0.15, GRI +0.68 (both n.s.) |
| + dose cap 16× | **79.3%** | 2.9% | 1.0% | 27.9 | 95% | TIR +0.86 (p < 0.001), but TBR **+0.94** (p < 0.001), TBR<54 **+0.61** (p = 0.006), GRI **+0.55** (p = 0.027) |
| + distributional critics (TQC) | 78.2% | 3.5% | 1.2% | 30.0 | 93% | TIR −0.21 (n.s.), but TBR **+1.55** (p < 0.001), TBR<54 **+0.80** (p < 0.001) |

**None of the three is an improvement, and two of them cost safety.** The
meal features change nothing measurable. The wider cap buys time in range by
accepting more lows, and the Glycemia Risk Index — which weights a low two to
three times a high — rates that as a net *loss*. TQC, chosen precisely
because its truncated critics are supposed to curb over-dosing, nearly
doubles time below range (3.5% vs 1.9%) and triples severe lows for no gain
in time in range; on 30 days that difference was invisible (TBR +0.25,
p = 0.21). Both the cap and TQC make the agent significantly worse than the
tuned PID on hypoglycemia again, which the control is not.

Two things are worth keeping from the attempt:

* **The wider cap is not "a higher ceiling".** The residual scale is relative
  to the action space, so moving the cap from 8× to 16× does not just raise
  the maximum dose, it widens *every* correction in both directions: at
  scale 0.5 the agent swings ±3.5× basal around the PID at cap 8 and ±7.5× at
  cap 16. A fourth run settles it: at cap 16 with the residual scale halved
  to 0.25, so the swing matches the control's, the gain disappears
  (78.0% ± 0.9 TIR vs the control's 77.9% ± 0.9; +0.09 paired, n.s.). The
  extra *ceiling* does nothing; the extra *swing* buys time in range and
  pays for it in lows.
* **A 30-day result of a point or two is not a result.** The cap looked
  significant and positive on 30 days and reversed sign on 120; TQC's
  hypoglycemia penalty was invisible on 30 days and is one of the largest
  effects here on 120. The same lesson the extended test taught the first
  time around, learned twice more.

**Why the meal features changed nothing: the agent already anticipates.**
`scripts/meal_response.py` aligns dose and glucose to the start of every
unannounced meal (81 meals over the 30 test days):

![Response to unannounced meals](docs/meal_response.png)

Both agents front-load insulin relative to the tuned PID — 35–37% of the
four-hour dose lands in the first hour, against 32% for the PID — and both
then back off an hour earlier than it does, which is what keeps them out of
the late post-meal lows. But the agent *with* the explicit detector does
this no more than the control does (35.1% vs 36.6%). The 1 h of CGM history
and the time-of-day features the v2 observation already carries apparently
contain the meal signal, so a hand-built detector adds nothing. If this is
to be pushed further, the information has to come from outside the CGM
trace, not from a better reading of it.

**A reproducibility control.** These runs were trained in a rebuilt container
with a newer PyTorch, so the recipe was re-run from scratch as a control
rather than compared against the stored numbers. The control reproduces the
stored result (TIR +0.13, p = 0.12; no metric significantly different), and
every *deterministic* baseline reproduces its stored per-day results exactly —
only the random-insulin sanity floor differs, because its RNG stream changed
with the library versions. The earlier comparisons therefore still stand.

### Constrained RL: a hypoglycemia budget instead of a price (preliminary)

Every reward above fixes the exchange rate between time in range and time
low by hand — Magni's risk curve, the zone reward's −1, the GRI's 2.4. But
the clinical target is not a price, it is a **constraint**: TBR < 4% of the
day. `--tbr-limit 0.04` optimizes the reward subject to that budget by
*learning* the price (Lagrangian relaxation, `diabetes_rl/constraints.py`):
the reward becomes `r − λ·cost` with `cost = 1` on a step below 70 mg/dL,
and λ is raised by dual ascent while the budget is exceeded and lowered
while it is not. An agent comfortably inside the budget pays nothing for
dosing harder; one that drifts over pays an increasing price. The constraint
is applied during training only, so the policy that comes out is an ordinary
policy and is scored exactly like every other one here.

> **Preliminary: 2 seeds per arm, 30 test days, no extended test yet.** The
> rest of this section's results rest on 4–5 seeds and 120 days, and this
> project has twice watched a 30-day effect of this size reverse. Read the
> numbers below as a reason to finish the study, not as a result.

| 30 days | Seeds | TIR ↑ | TBR <70 ↓ | TBR <54 ↓ | GRI ↓ |
|----|----|----|----|----|----|
| Control: GRI reward, no constraint | 4 | 77.9% | 1.74% | 0.33% | 27.6 |
| **GRI reward + TBR budget** | 2 | 78.5% | **0.83%** | **0.03%** | **25.6** |
| Zone reward, no constraint | 4 | 77.5% | 2.45% | 0.77% | 28.9 |
| **Zone reward + TBR budget** | 2 | 78.2% | 1.60% | 0.33% | 27.1 |

Paired over the same 30 days, the GRI-reward arm cuts time below range by
0.91 points (p = 0.003), severe lows by 0.30 (p = 0.043) and the GRI by 1.96
(p = 0.037) against its own control, at no cost in time in range (+0.60,
n.s.). The constraint also repairs the zone reward's weak spot — the extra
hypoglycemia it bought with its extra time in range — cutting TBR by 0.85
points (p = 0.009). In training, λ rises to ~4.7 while the episode TBR rate
sits near 5–6%, i.e. the budget binds for most of the run.

To finish it: seeds 2–3 of both arms, the `v4-zone-sel` control that
separates the constraint from the GRI-based checkpoint selection, then
ensembles and the 120-day extended test.

``` bash
python scripts/train_pooled.py --env-version v2 --residual 0.5 --reward gri \
    --tbr-limit 0.04 --tag v4-lag-gri --seed 2
python scripts/train_pooled.py --env-version v2 --residual 0.5 --reward zone \
    --select-reward gri --tbr-limit 0.04 --tag v4-lag-zone --seed 2
```

### Residual RL on top of the tuned PID

Plain agents learn the whole controller from scratch and, with the Magni
reward, landed 4–5 TIR points below the tuned PID. Residual RL **keeps the PID and learns a bounded
correction to it** (`--residual SCALE`, `ResidualPIDWrapper`):

```
final action = clip(a_PID + scale × a_agent, −1, 1)      (v2 basal-relative action space)
```

* `a_PID` is the tuned `BasalPIDController`'s dose written in the v2 action
  space. An agent action of 0 reproduces the PID exactly (a unit test checks
  the blood-glucose trace is identical), and `train_pooled.py`
  **zero-initializes the policy's output layer**, so the *untrained* agent is
  the tuned PID: learning starts from the strongest classical controller
  instead of from random dosing, and every validation checkpoint is a
  refinement of it.
* `scale` bounds the agent's authority (0.5: from basal it can go from 0.5×
  to 4.5×). This also keeps exploration close to a safe controller. Scale
  1.0 was slightly more conservative and 1.3 TIR points worse (p = 0.002).
* The observation is the v2 observation plus the PID's proposal and its
  integral term, so the agent sees what it is correcting. Information used:
  CGM and the prescribed basal rate only, exactly like the PID and the plain
  v2 agent.

Same budget as every other run (500k steps, 6 workers, checkpoint chosen on
the validation patients). Validation scores were also far steadier than plain
SAC's (best checkpoints at 100–225k steps, little drift afterwards).

![What the residual agent learned](docs/residual_analysis.png)

**What it learned** (5-seed median ensemble on the 30 held-out test days,
`scripts/analyze_residual.py`): it gives about the same total insulin as the
PID (0.97×) but redistributes it.

* **Less insulin overnight** (21:00–05:00, down to −0.8× basal): 76% of the
  PID's time below 70 mg/dL falls between 21:00 and 06:00, where its late
  corrections stack with dinner insulin. In the example day the PID drives
  adolescent#010 to 56 mg/dL at about 04:00; the agent's version of that day
  has no low (TIR 73% → 87%, TBR 12.1% → 0%).
* **More insulin before and around lunch and dinner** (10–12 h and 17–18 h):
  anticipation it can only learn from the time-of-day features, because
  meals are never announced.
* **Less insulin at almost every glucose level, more above 250 mg/dL.**

**With the GRI reward** (`--reward gri`, finding 8) the agent keeps the
overnight reduction but moves that insulin into the day: about +0.2–0.4×
basal from 06:00 to 18:00, around meals, and *less* insulin above
250 mg/dL, where stacked corrections cause the next low. Total insulin is
unchanged (1.00× the PID's); it has higher TIR than the PID on 20 of the 30
days ([figure](docs/residual_gri_analysis.png)).

For the Magni-reward agent it is not a uniform improvement: it has higher TIR than the PID on 13
of the 30 days and lower on others (worst: adult#001, about −10 TIR points on
two days, spending more time high; one child#008 day has more hypoglycemia,
9.0% vs 6.2%). Its gains come mostly from the three insulin-sensitive,
hypo-prone patients (child#009, child#008, adolescent#010).

``` bash
python scripts/train_pooled.py --env-version v2 --residual 0.5 --tag v2-res-sac --seed 0
python scripts/run_study.py --env-version v2 --residual 0.5 --tag v2-res-sac --seeds 0 1 2 3 4 --ensemble
python scripts/analyze_residual.py --model models/pooled/v2-res-sac/best_seed{0,1,2,3,4}/best_model \
    --example max-tbr-drop --out docs/residual_analysis.png
```

### Hybrid closed loop: residual RL on meal-announced basal-bolus

The same idea on top of the basal-bolus reference (`--residual-base bb`,
`ResidualBBWrapper`). This controller is **told the carbs of every meal**,
like a commercial "hybrid closed loop" where the user enters meals, so it
belongs to a different category than the CGM-only controllers above.
Basal-bolus has the best time in range of any baseline (79.7%) but too many
lows (5.7%; 10.9% in children). The agent multiplies its dose by
`1 + 0.5·a`: it can trim or enlarge a meal bolus by up to 50% and run basal
from 0.5× to 1.5×. Action 0 is basal-bolus exactly (unit test). A bolus is
~50–150× the basal rate, so the correction is multiplicative and the
observation uses log-scaled insulin features plus carbs on board.

| Controller (meals announced) | Seeds | Time in Range ↑ | TBR <70 ↓ | TBR <54 ↓ | GRI ↓ | Survived |
|----|----|----|----|----|----|----|
| Basal-bolus | – | 79.7% | 5.7% | 1.7% | 32 | 97% |
| Residual SAC on basal-bolus (Magni reward) | 4 | 72.0% ± 5.8 | 1.2% ± 0.9 | 0.3% | 32 | 94% |
| ↳ best seed (3) | 1 | 81.6% | 2.8% | 0.9% | 25 | 97% |
| **Residual SAC on basal-bolus (zone reward)** | 5 | **78.3% ± 3.3** | **3.0% ± 1.7** | 1.0% | **29** | 95% |
| ↳ ensemble of the 5 seeds | – | 79.5% | 3.6% | 0.9% | 29 | 97% |
| Residual SAC on basal-bolus (GRI reward) | 4 | 77.8% ± 1.0 | 3.2% ± 1.2 | 1.1% | 30 | 94% |
| ↳ ensemble of the 4 seeds | – | 79.5% | 2.5% | 0.9% | 27 | 93% |

![What the hybrid agent learned](docs/residual_bb_analysis.png)

What it learned (zone reward, 5-seed ensemble, 30 test days): it **trims
the lunch and dinner boluses** (breakfast's much less), cuts insulin when
glucose is below 140 mg/dL and adds a little above 180, using 0.93× the
insulin of basal-bolus overall. On the example day (the largest
reduction) two of the child's three post-meal lows disappear (TBR 24.4% →
7.5%, TIR 69% → 80%).

* **With the zone reward the hybrid keeps basal-bolus's time in range and
  removes about half its hypoglycemia.** Paired over the 30 days (seeds
  averaged): TBR −2.6 points (p = 0.005), TBR < 54 −0.7 (p = 0.03), TIR
  −1.4 (n.s.). By cohort it fixes basal-bolus's weak spot, the children
  (TBR 10.9% → 4.6%, TIR 68% → 73%), and gives a few TIR points back in
  adolescents and adults. Seeds vary (72–81% TIR); 3 of 5 sit at
  4.0–4.9% TBR, just above the 4% target. On the 120-day extended test the
  5-seed ensemble matches basal-bolus's time in range (80.5% vs 80.1%) with
  half its hypoglycemia (3.0% vs 5.9%) and severe lows (1.1% vs 2.3%; both
  p < 0.001).
* **The GRI reward gives the same hybrid as the zone reward** (no
  significant difference on any metric; 120-day ensemble 79.7% TIR, 2.8%
  TBR vs basal-bolus's 80.1% / 5.9%). The reward matters much less here
  than for the PID residual, because basal-bolus already has the time in
  range and the agent's job is mainly to trim boluses.
* **With the Magni reward it is safer but pays in time in range.** Averaged
  over seeds it cuts hypoglycemia by 4.4 points (p = 0.002) and severe lows
  by 1.4 (p = 0.018) but loses 7.8 TIR points (p = 0.01). Three of the four
  seeds became over-cautious (66–70% TIR, ~30% of the day high); the best
  one (81.6% TIR, 2.8% TBR, GRI 25) was its earliest checkpoint, closest to
  basal-bolus. The same reward lesson as finding 7, more strongly: a
  controller with lots of time in range to lose needs a reward that values it.
* **Where it fails:** every crash is in child#008, whose meals push even
  the PID over 600 mg/dL on 3 of 5 days. Day 4 crashes basal-bolus with a
  severe low after a large meal bolus (586 → 10 mg/dL); the zone-reward
  agents crash that day too, either the same way (2 seeds) or, having
  trimmed the bolus, above 600 mg/dL (3 seeds and the ensemble). Two seeds
  also crash day 2 with hyperglycemia, a day basal-bolus survives.
* **Bounding the correction matters more here.** With ±100% authority (dose
  0–2× basal-bolus, i.e. a meal bolus can be doubled or skipped) all four
  seeds peaked at 24k steps and then degraded until they crashed most
  validation days; those runs were stopped at 150–200k steps. ±50% avoided
  that collapse, but with the zone reward the validation score still swung
  between evaluations (best checkpoints mostly at 49k steps), so here
  checkpoint selection on validation patients does real work.

### Methodology fixes (default)

| Problem | Consequence | Fix |
|----|----|----|
| Best checkpoint chosen on the **test** patients | held-out scores biased upward | 21 train / 3 validation / 6 test split (`cohorts.train_val_test_split`); test set unchanged |
| simglucose's `reset()` **replays the same meal day** (scenario is drawn at construction) | `train_sac.py` trained on only `n_envs` distinct days; `evaluate.py`'s "5 episodes" were one day five times | `FreshEpisodeWrapper` (new day every training episode); a freshly seeded env per evaluation episode |
| Validation drew new random days at every evaluation | noisy "best checkpoint" | `FixedEpisodesWrapper`: the same fixed validation days every time |
| `setuptools>=81` removed `pkg_resources`, which simglucose imports | a fresh `pip install` cannot import simglucose | `setuptools<81` pinned; lock file re-encoded UTF-16 → UTF-8 |

### Why the agent overdoses: one action range for a 6× range of patients

Prescribed basal rates differ **6×** across the 30 virtual patients
(child#003 ≈ 0.005 U/min, adult#006 ≈ 0.029 U/min). The v1 agent acts in
absolute `[0, 0.1]` U/min for everyone, and SAC's *untrained, neutral* output
(0.05 U/min) is already **~10× a child's basal rate**. With only 12 minutes of
CGM history the policy cannot tell which patient it is dosing. That matches
the observed failure (over-dosing into hypoglycemia, very seed-dependent)
better than "SAC is unstable" does. Separately, the v1 terminal penalty (100)
is worth about **one step** of severe hypoglycemia (Magni risk ≈ 84 at
40 mg/dL, ≈ 400 at 10 mg/dL), so crashing is barely discouraged.

### v2 environment (`--env-version v2`, `GlucoseControlWrapper`)

| Change | Rationale |
|----|----|
| **Basal-relative action** in `[-1, 1]`: −1 = suspend, 0 = prescribed basal, +1 = 5× basal | one policy means the same thing for every patient; the network's neutral output is the safe clinical default. Pumps always know the prescribed basal |
| **Insulin-on-board** (2-compartment model, τ = 55 min) relative to basal | insulin acts for ~5 h; the last four doses (12 min) cannot represent that |
| **1 h CGM history** + least-squares trend | longer context for meals and trends |
| **Time of day** (sin/cos) | simglucose meals cluster at breakfast / lunch / dinner |
| **Normalized reward** in [−1, 1] + terminal penalty 1/(1−γ) | a crash is now strictly worse than any survivable day |
| Optional **safety shield** (`--shield`, `diabetes_rl/safety.py`) | predictive low-glucose suspend, as in commercial pumps: no insulin if CGM < 70 or the 30-min projection < 80 mg/dL |

### More algorithms (`--algo`, `diabetes_rl/algos.py`)

`sac` (original), `td3`, **`tqc`** (truncated quantile critics: curbs the
Q-overestimation that shows up here as over-dosing), **`crossq`** (more
sample-efficient per environment step, but its wide critics make each update
~4× costlier than SAC's on a CPU), `ppo`, and **`recurrentppo`** (LSTM memory
for unobserved meals / insulin).

### ~11× faster simulator (`diabetes_rl/fastsim.py`)

Profiling showed ~90% of simglucose's time was not physics: its ODE reads ~40
patient parameters as attributes of a pandas Series on every derivative
evaluation. `fastsim` hands the solver plain floats while it integrates
(31 → ~350 simulator steps/s per core). Parameter values are bit-identical;
the insulin dose is carried as a float64 instead of a 1-element float32
array, which moved blood glucose by at most 0.0002 mg/dL over 12 simulated
days with identical TIR/TBR. It is on by default (`DIABETES_RL_FASTSIM=0`
turns it off) and a unit test compares it against simglucose's own step. A
500k-step study run now takes about 1–2 CPU-hours instead of 10+.

### A stronger classical baseline (`BasalPIDController`, `scripts/tune_pid.py`)

A PID that doses *around the patient's prescribed basal rate*, with
per-patient scaling, anti-windup and a least-squares trend: the same
information the v2 agent has. Its gains are tuned by random search on the
**training** patients only (Glycemia Risk Index objective), never on test
patients.

### Evaluation upgrades (`scripts/benchmark.py`)

* Extra baselines: prescribed basal, and meal-announced basal-bolus (`--with-bb`).
* **Ensembles**: `--model A B C` also scores the median action of several
  seeds. Training-seed variance is the dominant effect, and a median of three
  policies needs two of them to agree before it overdoses.
* `--shield` puts the same safety shield in front of *every* controller, including v1 models.
* Clinical metrics in the CSV: TBR < 54, TAR > 250, CV, LBGI/HBGI and the
  Glycemia Risk Index, alongside the consensus targets (TIR > 70%, TBR < 4%).
* Each controller runs in its own freshly seeded env (identical day); the
  agent's env is rebuilt from the `config.json` saved at training time.

### Running the v2 study

``` bash
python -m pytest -q
python scripts/run_study.py --env-version v2 --algo tqc --tag v2-tqc --ensemble --shield-eval --with-bb
python scripts/run_study.py --env-version v2 --algo crossq --tag v2-crossq --ensemble
python scripts/tune_pid.py --candidates 60          # tuned classical baseline
python scripts/compare_studies.py                   # every configuration side by side
```

Long runs are **resumable**: `train_pooled.py` snapshots the model, replay
buffer and validation history every 25k steps (`--resume-freq`), and simply
rerunning the same command continues from the last snapshot. When several
runs share one machine, `--vec-env dummy` keeps each run's environments
in-process (one PyTorch process per run instead of one per environment).

## Project Structure

```         
diabetes_rl/                  reusable package
├── envs.py                   simglucose Gymnasium env registration + factory
├── wrappers.py               v1 + v2 + residual-PID agent wrappers, episode control, env factory
├── cohorts.py                patient cohorts + train/validation/test splits
├── patients.py               per-patient basal rate, CR, CF (pump settings)
├── rewards.py                asymmetric reward functions (Magni, zone)
├── baselines.py              PID, basal-scaled PID, prescribed-basal, basal-bolus
├── safety.py                 predictive low-glucose-suspend safety shield
├── fastsim.py                ~11x faster simglucose, same results
├── algos.py                  SAC / TD3 / TQC / CrossQ / PPO / RecurrentPPO factory
├── config.py                 run config.json -> identical eval env
├── metrics.py                glycemic metrics (TIR, TBR, CV, LBGI/HBGI, GRI)
└── sac_scratch.py            SAC implemented from scratch in PyTorch
scripts/
├── check_env.py              environment sanity check (random policy)
├── pid_baseline.py           run + plot the PID baseline
├── train_sac.py              train SAC (single patient; parallel envs, checkpoints)
├── train_pooled.py           pooled multi-patient training, validation-based selection
├── train_scratch.py          train the from-scratch SAC
├── evaluate.py               agent vs PID, head-to-head plot
├── benchmark.py              baselines vs agent(s)/ensemble (+ shield, significance test)
├── run_study.py              train + benchmark several seeds end to end
├── compare_studies.py        all configurations side by side (table + figure)
├── analyze_residual.py       what a residual agent changes vs its base controller (figure)
├── paired_days.py            day-by-day paired tests between benchmark CSVs
├── tune_pid.py               tune the basal-scaled PID on training patients
├── plot_study.py             multi-seed study figure
└── plot_training.py          learning curve from the eval logs
tests/                        fast unit tests (python -m pytest -q)
docs/                         figures and the methods deep-dive
requirements.txt              dependencies
requirements-lock.txt         exact pinned versions (reproducibility)
```

## Installation

Requires [Anaconda/Miniconda](https://docs.conda.io/). Tested on Windows
with Python 3.11.

``` bash
conda create -n diabetes-rl python=3.11 -y
conda activate diabetes-rl
pip install -r requirements.txt
```

For exact reproducibility, use the pinned versions:
`pip install -r requirements-lock.txt`.

## Reproducing the Results

``` bash
# 1. Sanity-check the environment (random policy)

python scripts/check_env.py

# 2. Run the PID baseline

python scripts/pid_baseline.py

# 3. Train the agent (parallel envs; checkpoints + best-model saving)

python scripts/train_sac.py --timesteps 200000 --n-envs 6

# 4. Plot the learning curve

python scripts/plot_training.py

# 5. Benchmark agent vs PID vs random (multi-patient, multi-seed)

python scripts/benchmark.py --model models/best/best_model --seeds 5

# 6. Generalization study: pooled training (21 train / 3 validation / 6 held-out),

#    then benchmark on the HELD-OUT set (train_pooled.py prints the exact command)

python scripts/train_pooled.py --timesteps 500000 --n-envs 6 --seed 0

# 7. Whole study in one command (several seeds + aggregate); v2 options above

python scripts/run_study.py --seeds 0 1 2

# Optional: watch training live

tensorboard --logdir logs
```

## Roadmap

-   [x] Gymnasium environment, state/reward engineering, PID baseline
-   [x] SAC training pipeline (parallel envs, checkpointing, best-model
    eval)
-   [x] From-scratch SAC implementation in PyTorch
-   [x] Rigorous multi-patient × multi-seed benchmark harness
-   [x] Diagnosed & fixed the action-space failure mode
-   [x] Agent beats PID on its *training* patient (92% vs 84% TIR) — but
    overfits to unseen patients (documented above)
-   [x] Cross-patient generalization study: pooled training on 24
    patients, held-out evaluation on 6 unseen patients × 3 training seeds
    — result: ties PID on Time-in-Range, worse on hypoglycemia, high
    seed variance (documented above)
-   [x] Review fixes: leakage-free model selection, fresh meal day per
    episode, fixed validation days, install pin (see [v2](#v2-review-fixes-and-a-redesigned-agent))
-   [x] v2 env (basal-relative action, IOB, time of day, normalized reward),
    safety shield, TQC / CrossQ / TD3 / PPO / RecurrentPPO, seed ensembles,
    basal and basal-bolus baselines, clinical metrics, unit tests
-   [x] **v2 multi-seed study** (21 runs; results above): the v2 env removes
    the overdosing and the seed-to-seed safety variance
-   [x] Tuned, patient-scaled PID (`BasalPIDController`) as a stronger
    classical baseline
-   [x] **Residual RL on top of the tuned PID** (5 seeds + scale ablation):
    matches the PID's time in range with less hypoglycemia; +4.9 TIR over
    plain SAC
-   [x] Finished the stopped v2-SAC and 8x-cap seed-4 runs
-   [x] Hybrid closed loop (meals announced): residual RL on basal-bolus
    keeps its time in range and halves its hypoglycemia (120-day test)
-   [x] Beat the tuned PID on every glycemic metric with CGM only:
    residual SAC with a Glycemia Risk Index reward (120-day test)
-   [x] Reward vs residual ablation: plain SAC with the GRI reward matches
    the PID's TIR with fewer lows; the residual structure adds ~2 TIR
-   [x] Hybrid closed loop with the GRI reward (same as the zone reward)
-   [ ] A less variable hybrid (more seeds, early stopping, a bolus-only
    correction)
-   [~] Constrained RL (`--tbr-limit`): implemented and tested; 2 of 4 seeds
    per arm run, and both arms cut hypoglycemia significantly at no cost in
    time in range. Needs the remaining seeds and the 120-day test
-   [ ] Avoid the remaining hyperglycemic crashes (child#008): an explicit
    high-glucose constraint, or meal announcement
-   [ ] RecurrentPPO seed 2 and CrossQ (supported by `train_pooled.py`;
    runs are resumable)
-   [x] Residual ablations: scale 0.5 vs 1.0; Magni vs zone reward (zone
    beats the PID on TIR, at a cost in the children's hypoglycemia)
-   [ ] Ablations: v1 vs v2 state; absolute vs basal-relative action;
    shield during training vs evaluation only
-   [ ] Constrained RL (maximize TIR subject to TBR < 4%, e.g. Lagrangian SAC/PPO)
-   [ ] Meal-announced (hybrid closed-loop) agent, compared against basal-bolus
-   [ ] Validate from-scratch SAC matches Stable-Baselines3

## References & Acknowledgements

-   Xie, J. *simglucose: a Type-1 Diabetes simulator* —
    <https://github.com/jxx123/simglucose>
-   Man et al. (2014). *The UVA/PADOVA Type 1 Diabetes Simulator: New
    Features.* J. Diabetes Sci. Technol.
-   Haarnoja et al. (2018). *Soft Actor-Critic.*
    <https://arxiv.org/abs/1801.01290>
-   Magni et al. (2007). *Evaluating the efficacy of closed-loop glucose
    regulation.* (glycemic risk index)
-   Raffin et al. (2021). *Stable-Baselines3.* JMLR.

A detailed code/architecture deep-dive is in
[`Glucose_RL_Pipeline_Deep_Dive.docx`](Glucose_RL_Pipeline_Deep_Dive.docx).

## Author

**Zubair Malik** — Master of Data Science, Monash University, Melbourne.

## License

MIT — see [LICENSE](LICENSE).

------------------------------------------------------------------------

<div align="center">

<sub>Built as a portfolio project exploring reinforcement learning for
healthcare control problems.</sub>

</div>