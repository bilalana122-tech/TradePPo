from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .reward import RewardConfig, RewardEngine


@dataclass
class CommunicationConfig:
    action_scale: float = 1.0
    max_quantity: int = 20
    flat_threshold: float = 0.05


class VnpyCommunicationStrategy:
    """Communication strategy bridge between vn.py and an RLlib PPO policy endpoint."""

    def __init__(
        self,
        policy_client: Any,
        reward_config: Optional[RewardConfig] = None,
        comm_config: Optional[CommunicationConfig] = None,
    ):
        self.policy_client = policy_client
        self.reward_engine = RewardEngine(reward_config or RewardConfig())
        self.comm_config = comm_config or CommunicationConfig()
        self.last_equity: Optional[float] = None
        self.held_steps = 0

    @staticmethod
    def expected_observation_shapes() -> Dict[str, tuple[int, ...]]:
        return {
            "footprint": (64,),
            "vwap": (8,),
            "poc": (8,),
            "vcd": (16,),
            "order_book": (128,),
            "position": (8,),
            "orders": (32,),
            "capital": (8,),
            "trading_volume": (8,),
            "kline_30s": (30, 16),
            "kline_1m": (30, 16),
            "kline_5m": (30, 16),
        }

    @staticmethod
    def _shape_of(value: Any) -> tuple[int, ...]:
        if isinstance(value, list) and value and isinstance(value[0], list):
            return (len(value), len(value[0]))
        if isinstance(value, list):
            return (len(value),)
        return ()

    def build_observation(self, market_state: Dict[str, Any], account_state: Dict[str, Any]) -> Dict[str, List[Any]]:
        """Assemble PPO observation tensors with independent feature groups."""
        obs = {
            "footprint": list(market_state["footprint"]),
            "vwap": list(market_state["vwap"]),
            "poc": list(market_state["poc"]),
            "vcd": list(market_state["vcd"]),
            "order_book": list(market_state["order_book"]),
            "position": list(account_state["position"]),
            "orders": list(account_state["orders"]),
            "capital": list(account_state["capital"]),
            "trading_volume": list(market_state["trading_volume"]),
            "kline_30s": [list(v) for v in market_state["kline_30s"]],
            "kline_1m": [list(v) for v in market_state["kline_1m"]],
            "kline_5m": [list(v) for v in market_state["kline_5m"]],
        }
        for key, expected in self.expected_observation_shapes().items():
            if self._shape_of(obs[key]) != expected:
                raise ValueError(f"Invalid shape for {key}: got {self._shape_of(obs[key])}, expected {expected}")
        return obs

    def infer_action(self, observation: Dict[str, List[Any]]) -> Dict[str, float]:
        logits = self.policy_client.compute_action(observation)
        long_score = float(logits[0])
        short_score = float(logits[1])
        scaled_quantity = round(float(logits[2]) * self.comm_config.action_scale)
        quantity = int(max(0, min(self.comm_config.max_quantity, scaled_quantity)))

        edge = long_score - short_score
        if abs(edge) < self.comm_config.flat_threshold:
            side = "flat"
        elif edge > 0:
            side = "long"
        else:
            side = "short"

        return {
            "side": side,
            "quantity": quantity,
            "long_score": long_score,
            "short_score": short_score,
            "edge": edge,
        }

    def on_bar(self, market_state: Dict[str, Any], account_state: Dict[str, Any]) -> Dict[str, Any]:
        obs = self.build_observation(market_state, account_state)
        action = self.infer_action(obs)

        current_equity = float(account_state["equity"])
        step_profit = 0.0 if self.last_equity is None else current_equity - self.last_equity
        self.last_equity = current_equity

        self.held_steps = 0 if action["side"] == "flat" or action["quantity"] == 0 else self.held_steps + 1

        reward = self.reward_engine.compute(
            step_profit=step_profit,
            current_drawdown=float(account_state["drawdown"]),
            turnover=float(account_state["turnover"]),
            position_held_steps=self.held_steps,
            stopped_loss=bool(account_state.get("stopped_loss", False)),
        )

        self.policy_client.log_experience(obs, action, reward)
        return {"action": action, "reward": reward, "equity": current_equity, "step_profit": step_profit}
