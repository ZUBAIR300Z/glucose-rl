"""
Constrained RL: keep hypoglycemia under an explicit budget instead of pricing
it into the reward by hand.

Every reward here trades time-in-range against time-low at a *fixed* exchange
rate chosen by whoever wrote the reward (Magni's risk curve, the zone reward's
-1, the Glycemia Risk Index's 2.4). The clinical target is not a price, it is
a **constraint**: time below 70 mg/dL < 4% of the day. Lagrangian relaxation
optimizes the reward subject to that constraint by learning the price:

    maximize  E[sum r]  subject to  E[fraction of steps below 70] <= limit
    ->        maximize  E[sum (r - lambda * cost)]

with ``cost`` = 1 on a step below 70 and ``lambda >= 0`` raised while the
budget is exceeded and lowered while it is not (dual gradient ascent, updated
once per finished episode):

    lambda <- clip(lambda + lr * (episode cost rate - limit), 0, lambda_max)

So an agent that is comfortably inside the budget pays nothing for dosing
harder (lambda decays to 0 and it is free to chase time in range), and one
that drifts over pays an increasing price until it comes back. The exchange
rate is discovered rather than assumed.

``LagrangianState`` is shared by all training workers, so with ``--n-envs 6``
the dual variable is updated six times per six finished episodes.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

HYPO_THRESHOLD = 70.0   # mg/dL; the consensus target is < 4% of the day below this


class LagrangianState:
    """The dual variable of the hypoglycemia constraint, shared across workers."""

    def __init__(self, limit: float = 0.04, lr: float = 0.5, lam_max: float = 5.0,
                 lam0: float = 0.0):
        self.limit = float(limit)
        self.lr = float(lr)
        self.lam_max = float(lam_max)
        self.lam = float(lam0)
        self.episodes = 0
        self.last_rate = 0.0

    def update(self, cost_rate: float) -> float:
        """Dual ascent on one finished episode's cost rate; returns the new lambda."""
        self.last_rate = float(cost_rate)
        self.lam = float(np.clip(self.lam + self.lr * (cost_rate - self.limit), 0.0, self.lam_max))
        self.episodes += 1
        return self.lam

    def __repr__(self):
        return (f"LagrangianState(limit={self.limit:g}, lambda={self.lam:.3f}, "
                f"last_rate={self.last_rate:.3f}, episodes={self.episodes})")


class ConstrainedRewardWrapper(gym.Wrapper):
    """Subtract ``lambda * cost`` from the reward and run the dual update.

    Sits on top of the agent wrapper, so it sees the final reward and leaves the
    observation and the action untouched: the policy that comes out is an
    ordinary policy and is evaluated exactly like any other. Applied during
    TRAINING only -- evaluation and benchmarking must score the real reward.
    """

    def __init__(self, env, state: LagrangianState, threshold: float = HYPO_THRESHOLD):
        super().__init__(env)
        self.state = state
        self.threshold = float(threshold)
        self.n_steps = 0
        self.n_cost = 0

    def reset(self, **kwargs):
        self.n_steps, self.n_cost = 0, 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        cost = float(info.get("bg", self.threshold) < self.threshold)
        self.n_steps += 1
        self.n_cost += int(cost)
        reward = float(reward) - self.state.lam * cost
        if terminated or truncated:
            self.state.update(self.n_cost / max(self.n_steps, 1))
        info = dict(info, cost=cost, lagrange_lambda=self.state.lam)
        return obs, reward, terminated, truncated, info
