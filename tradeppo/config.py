from __future__ import annotations

from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.models import ModelCatalog

from .model import AlphaStarLikePPOModel


def register_model() -> None:
    ModelCatalog.register_custom_model("alpha_star_like_ppo", AlphaStarLikePPOModel)


def build_ppo_config() -> PPOConfig:
    """Build optimized PPO config for quantitative trading with risk-aware rewards."""
    register_model()

    return (
        PPOConfig()
        .environment(
            env="TradePPOEnv",
            env_config={
                "reward_mode": "risk_adjusted",
                "multi_timeframe": ["30s", "1m", "5m"],
                "reward": {
                    "drawdown_threshold": 0.02,
                    "drawdown_lambda": 5.0,
                    "turnover_lambda": 0.1,
                    "sharpe_window": 128,
                },
            },
        )
        .framework("torch")
        .training(
            gamma=0.995,
            lr=7.5e-5,
            lambda_=0.95,
            use_gae=True,
            clip_param=0.12,
            vf_clip_param=15.0,
            grad_clip=0.5,
            entropy_coeff=0.002,
            train_batch_size=8192,
            sgd_minibatch_size=512,
            num_sgd_iter=20,
            model={
                "custom_model": "alpha_star_like_ppo",
                "custom_model_config": {
                    "hidden_dim": 512,
                    "tower_width": 4096,
                },
            },
        )
        .rollouts(num_rollout_workers=4, rollout_fragment_length=256)
        .resources(num_gpus=1)
    )
