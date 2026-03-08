from tradeppo.reward import RewardConfig, RewardEngine
from tradeppo.vnpy_comm_strategy import VnpyCommunicationStrategy


class DummyClient:
    def __init__(self):
        self.logged = []

    def compute_action(self, observation):
        return [0.9, 0.1, 3.4]

    def log_experience(self, obs, action, reward):
        self.logged.append((obs, action, reward))


def _market_state():
    return {
        "footprint": [0.0] * 64,
        "vwap": [0.0] * 8,
        "poc": [0.0] * 8,
        "vcd": [0.0] * 16,
        "order_book": [0.0] * 128,
        "trading_volume": [0.0] * 8,
        "kline_30s": [[0.0] * 16 for _ in range(30)],
        "kline_1m": [[0.0] * 16 for _ in range(30)],
        "kline_5m": [[0.0] * 16 for _ in range(30)],
    }


def _account_state(equity=1000.0):
    return {
        "position": [0.0] * 8,
        "orders": [0.0] * 32,
        "capital": [1000.0] * 8,
        "equity": equity,
        "drawdown": 0.01,
        "turnover": 0.2,
        "stopped_loss": False,
    }


def test_reward_engine_returns_float():
    engine = RewardEngine(RewardConfig())
    reward = engine.compute(1.0, 0.03, 0.2, 4, False)
    assert isinstance(reward, float)


def test_vnpy_strategy_flow():
    client = DummyClient()
    strategy = VnpyCommunicationStrategy(client)

    first = strategy.on_bar(_market_state(), _account_state(1000.0))
    second = strategy.on_bar(_market_state(), _account_state(1003.0))

    assert first["action"]["side"] == "long"
    assert second["step_profit"] == 3.0
    assert len(client.logged) == 2
