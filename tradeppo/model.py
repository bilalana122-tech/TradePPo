from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import gymnasium as gym
import torch
import torch.nn as nn
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.typing import ModelConfigDict, TensorType


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    input_dim: int


FEATURE_SPECS: Tuple[EncoderSpec, ...] = (
    EncoderSpec("footprint", 64),
    EncoderSpec("vwap", 8),
    EncoderSpec("poc", 8),
    EncoderSpec("vcd", 16),
    EncoderSpec("order_book", 128),
    EncoderSpec("position", 8),
    EncoderSpec("orders", 32),
    EncoderSpec("capital", 8),
    EncoderSpec("trading_volume", 8),
)

TIMEFRAME_SPECS: Tuple[EncoderSpec, ...] = (
    EncoderSpec("kline_30s", 16),
    EncoderSpec("kline_1m", 16),
    EncoderSpec("kline_5m", 16),
)


class MLPEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TimeframeHybridEncoder(nn.Module):
    """Hybrid LSTM + MLP feature extractor for 30s, 1m, and 5m K-lines."""

    def __init__(self, input_dim: int, hidden_dim: int, lstm_layers: int = 2):
        super().__init__()
        self.pre_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
        )
        self.post_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [B, T, F]
        b, t, f = x.shape
        mixed = self.pre_mlp(x.reshape(b * t, f)).reshape(b, t, -1)
        lstm_out, _ = self.lstm(mixed)
        return self.post_mlp(lstm_out[:, -1, :])


class AlphaStarLikePPOModel(TorchModelV2, nn.Module):
    """RLlib custom model with independent encoders and separate policy/value towers."""

    def __init__(
        self,
        obs_space: gym.Space,
        action_space: gym.Space,
        num_outputs: int,
        model_config: ModelConfigDict,
        name: str,
    ):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        hidden_dim = int(model_config.get("hidden_dim", 512))
        tower_width = int(model_config.get("tower_width", 4096))
        self.encoders = nn.ModuleDict({spec.name: MLPEncoder(spec.input_dim, hidden_dim) for spec in FEATURE_SPECS})
        self.timeframe_encoders = nn.ModuleDict(
            {spec.name: TimeframeHybridEncoder(spec.input_dim, hidden_dim) for spec in TIMEFRAME_SPECS}
        )

        fused_dim = hidden_dim * (len(self.encoders) + len(self.timeframe_encoders))

        self.policy_tower = nn.Sequential(
            nn.Linear(fused_dim, tower_width),
            nn.GELU(),
            nn.Linear(tower_width, tower_width),
            nn.GELU(),
            nn.Linear(tower_width, 2048),
            nn.GELU(),
        )
        self.value_tower = nn.Sequential(
            nn.Linear(fused_dim, tower_width),
            nn.GELU(),
            nn.Linear(tower_width, tower_width),
            nn.GELU(),
            nn.Linear(tower_width, 2048),
            nn.GELU(),
        )

        # Separate policy heads for action semantics; merged into RLlib logits tensor.
        self.long_head = nn.Linear(2048, 1)
        self.short_head = nn.Linear(2048, 1)
        self.quantity_head = nn.Linear(2048, max(1, num_outputs - 2))
        self._value_head = nn.Linear(2048, 1)
        self._last_value: torch.Tensor | None = None

    def _encode_inputs(self, input_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        encoded: List[torch.Tensor] = []
        for spec in FEATURE_SPECS:
            encoded.append(self.encoders[spec.name](input_dict[spec.name]))
        for spec in TIMEFRAME_SPECS:
            encoded.append(self.timeframe_encoders[spec.name](input_dict[spec.name]))
        return torch.cat(encoded, dim=-1)

    def forward(
        self,
        input_dict: Dict[str, Dict[str, TensorType]],
        state: List[TensorType],
        seq_lens: TensorType,
    ) -> Tuple[TensorType, List[TensorType]]:
        obs = input_dict["obs"]
        fused = self._encode_inputs(obs)

        policy_hidden = self.policy_tower(fused)
        value_hidden = self.value_tower(fused)

        logits = torch.cat(
            [
                self.long_head(policy_hidden),
                self.short_head(policy_hidden),
                self.quantity_head(policy_hidden),
            ],
            dim=-1,
        )
        self._last_value = self._value_head(value_hidden).squeeze(-1)
        return logits, state

    def value_function(self) -> TensorType:
        assert self._last_value is not None, "value_function called before forward"
        return self._last_value


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_budget_report(model: nn.Module, target: int = 100_000_000) -> Dict[str, float]:
    params = count_parameters(model)
    return {
        "parameters": float(params),
        "target": float(target),
        "ratio": float(params) / float(target),
        "delta": float(params - target),
    }
