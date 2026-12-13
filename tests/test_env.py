import numpy as np

from blackjack_ai.baselines import basic_strategy
from blackjack_ai.env import HIT, STAND, make_env


def test_observation_format():
    envs, obs = make_env(8, 0)
    total, dealer, soft = obs
    assert len(total) == 8
    assert total.min() >= 4 and total.max() <= 21
    assert dealer.min() >= 1 and dealer.max() <= 10
    assert soft.min() >= 0 and soft.max() <= 1
    envs.close()


def test_stand_ends_hand():
    envs, _ = make_env(64, 1)
    _, reward, terminated, _, _ = envs.step(np.full(64, STAND))
    assert terminated.all()
    for r in reward:
        assert r in [-1.0, 0.0, 1.0, 1.5]
    envs.close()


def test_blackjack_pays_3_to_2():
    envs, _ = make_env(5000, 3)
    _, reward, _, _, _ = envs.step(np.full(5000, STAND))
    assert 1.5 in reward
    envs.close()


def test_hit_gives_loss_or_nothing():
    envs, _ = make_env(64, 2)
    for _ in range(20):
        _, reward, terminated, _, _ = envs.step(np.full(64, HIT))
        for i in range(64):
            if terminated[i]:
                assert reward[i] == -1.0
            else:
                assert reward[i] == 0.0
    envs.close()


def test_basic_strategy_dealer_ace():
    assert basic_strategy((16, 1, False)) == HIT
    assert basic_strategy((16, 6, False)) == STAND
    assert basic_strategy((18, 1, True)) == HIT
