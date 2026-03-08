from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque


@dataclass
class RewardConfig:
    drawdown_threshold: float = 0.02
    drawdown_lambda: float = 5.0
    turnover_lambda: float = 0.1
    risk_free_rate: float = 0.0
    sharpe_window: int = 128
    holding_bonus: float = 0.01
    stop_loss_bonus: float = 0.5
    tail_risk_lambda: float = 2.0
    inactivity_penalty: float = 0.001
    win_streak_bonus: float = 0.02


class RewardEngine:
    """Risk-adjusted reward shaping for PPO quantitative trading."""

    def __init__(self, config: RewardConfig):
        self.config = config
        self.returns: Deque[float] = deque(maxlen=config.sharpe_window)
        self.positive_steps = 0

    def _drawdown_penalty(self, current_drawdown: float) -> float:
        excess = max(0.0, current_drawdown - self.config.drawdown_threshold)
        return self.config.drawdown_lambda * excess

    def _sharpe_component(self) -> float:
        if len(self.returns) < 2:
            return 0.0
        values = list(self.returns)
        mean = (sum(values) / len(values)) - self.config.risk_free_rate
        variance = sum((x - (mean + self.config.risk_free_rate)) ** 2 for x in values) / len(values)
        std = variance ** 0.5
        return mean / (std + 1e-6)

    def compute(
        self,
        step_profit: float,
        current_drawdown: float,
        turnover: float,
        position_held_steps: int,
        stopped_loss: bool,
    ) -> float:
        self.returns.append(step_profit)
        reward = step_profit

        reward -= self._drawdown_penalty(current_drawdown)
        reward += self._sharpe_component()
        reward -= self.config.turnover_lambda * turnover

        if position_held_steps > 3 and step_profit > 0:
            reward += self.config.holding_bonus

        if stopped_loss:
            reward += self.config.stop_loss_bonus

        if step_profit < 0:
            reward -= self.config.tail_risk_lambda * abs(step_profit)
            self.positive_steps = 0
        elif step_profit > 0:
            self.positive_steps += 1
            if self.positive_steps >= 3:
                reward += self.config.win_streak_bonus
        else:
            reward -= self.config.inactivity_penalty

        return float(reward)
