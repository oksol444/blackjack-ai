import random

from blackjack_ai.env import HIT, STAND

rng = random.Random(0)


def random_policy(state):
    return rng.choice([HIT, STAND])


# Dobieraj poniżej 17
def dealer_policy(state):
    if state[0] < 17:
        return HIT
    return STAND


# Strategia podstawowa bez double i split
def basic_strategy(state):
    total, dealer, soft = state
    # As krupiera jest najsilniejszy
    if dealer == 1:
        dealer = 11

    if soft:
        if total >= 19:
            return STAND
        if total == 18 and dealer <= 8:
            return STAND
        return HIT

    if total >= 17:
        return STAND
    if total >= 13 and dealer <= 6:
        return STAND
    if total == 12 and 4 <= dealer <= 6:
        return STAND
    return HIT
