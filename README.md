# TradePPo

RLlib PPO + vn.py communication-strategy scaffold for quantitative trading.

## Architecture

- **AlphaStar-style multi-encoder input path** with independent encoders for:
  - footprint, VWAP, POC, VCD, order book
  - position, orders, capital, trading volume
  - multi-timeframe K-lines: `30s`, `1m`, `5m`
- **Hybrid sequence core**: each K-line stream uses an MLP pre-encoder + LSTM + MLP projector.
- **Policy/Critic separation**: independent policy and value towers.
- **Action outputs**: long score, short score, quantity score.
- **Parameter budget helper**: report model size against the 0.1B target.

## Reward Optimization (core)

Reward is risk-adjusted rather than pure PnL:

- drawdown-threshold penalty
- sliding-window Sharpe component
- turnover penalty
- dense credit assignment (holding bonus)
- stop-loss behavior bonus
- tail-risk punishment for negative steps
- inactivity penalty and win-streak shaping

## Files

- `tradeppo/model.py`: RLlib model (`AlphaStarLikePPOModel`) and parameter utilities.
- `tradeppo/reward.py`: reward engine and configurable reward terms.
- `tradeppo/vnpy_comm_strategy.py`: vn.py <-> PPO communication bridge.
- `tradeppo/config.py`: tuned PPO config builder.

## Quick Validation

```bash
python -m compileall tradeppo
python - <<'PY'
from tradeppo.reward import RewardConfig, RewardEngine
eng = RewardEngine(RewardConfig())
print(round(eng.compute(1.2, 0.01, 0.3, 5, False), 4))
PY
```
