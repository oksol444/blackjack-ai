import os
import sys
import time

import numpy as np
import torch
from torch import nn

from blackjack_ai.baselines import basic_strategy, dealer_policy, random_policy
from blackjack_ai.env import ACTION_NAMES, make_env

# Ustawienia
ITERATIONS = 60
TABLES = 1024
STEPS = 64
MINIBATCH = 2048
EVAL_GAMES = 500_000
SEED = 42
MODEL_PATH = "models/dqn.pt"

DEALER_CARDS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]


# Wejście sieci: suma gracza, karta krupiera, miękki As
def encode(states):
    total = nn.functional.one_hot(states[:, 0].clamp(4, 21) - 4, 18)
    dealer = nn.functional.one_hot(states[:, 1] - 1, 10)
    soft = states[:, 2].unsqueeze(1)
    return torch.cat([total, dealer, soft], dim=1).float()


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(29, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, states):
        return self.layers(encode(states))


def obs_to_array(obs):
    return np.stack(obs, axis=1).astype(np.int64)


def to_tensor(arrays, dtype, device):
    return torch.tensor(np.concatenate(arrays), dtype=dtype, device=device)


# Ruch z najwyższą oceną sieci
def net_actions(net, states, device):
    with torch.no_grad():
        q = net(torch.tensor(states, device=device))
    return q.argmax(1).cpu().numpy()


def choose_actions(strategy, states, net, device):
    if strategy == "AI":
        return net_actions(net, states, device)
    actions = []
    for s in states:
        state = (int(s[0]), int(s[1]), bool(s[2]))
        if strategy == "losowa":
            actions.append(random_policy(state))
        elif strategy == "jak krupier":
            actions.append(dealer_policy(state))
        else:
            actions.append(basic_strategy(state))
    return np.array(actions)


def evaluate(strategy, games, net, device):
    envs, obs = make_env(TABLES, 12345)
    results = []
    finished = 0
    while finished < games:
        actions = choose_actions(strategy, obs_to_array(obs), net, device)
        obs, reward, terminated, truncated, _ = envs.step(actions)
        done = terminated | truncated
        results.append(reward[done])
        finished += done.sum()
    envs.close()
    r = np.concatenate(results)[:games]
    return r.mean(), (r > 0).mean(), (r == 0).mean()


def train(device):
    net = QNetwork().to(device)
    target_net = QNetwork().to(device)
    target_net.load_state_dict(net.state_dict())
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    rng = np.random.default_rng(SEED)
    envs, obs = make_env(TABLES, SEED)

    for it in range(1, ITERATIONS + 1):
        # Na początku więcej losowych ruchów
        epsilon = max(0.1, 1 - it / (ITERATIONS / 2))
        # Pod koniec mniejsze kroki nauki
        if it > ITERATIONS * 0.8:
            for group in optimizer.param_groups:
                group["lr"] = 0.0001

        states, actions, rewards, next_states, dones = [], [], [], [], []
        for _ in range(STEPS):
            s = obs_to_array(obs)
            a = net_actions(net, s, device)
            explore = rng.random(TABLES) < epsilon
            a[explore] = rng.integers(0, 2, explore.sum())
            obs, r, terminated, truncated, _ = envs.step(a)
            states.append(s)
            actions.append(a)
            rewards.append(r)
            dones.append(terminated | truncated)
            next_states.append(obs_to_array(obs))

        S = to_tensor(states, torch.long, device)
        A = to_tensor(actions, torch.long, device)
        R = to_tensor(rewards, torch.float32, device)
        D = to_tensor(dones, torch.bool, device)
        NS = to_tensor(next_states, torch.long, device)

        # Cel: nagroda albo najlepsza ocena następnego stanu
        with torch.no_grad():
            targets = torch.where(D, R, target_net(NS).max(1).values)

        order = torch.randperm(len(S), device=device)
        for start in range(0, len(S), MINIBATCH):
            batch = order[start:start + MINIBATCH]
            predicted = net(S[batch]).gather(1, A[batch].unsqueeze(1)).squeeze(1)
            loss = nn.functional.mse_loss(predicted, targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        target_net.load_state_dict(net.state_dict())

        if it % 10 == 0:
            ev = evaluate("AI", 100_000, net, device)[0]
            print("iteracja", it, "/", ITERATIONS, " strata:", round(loss.item(), 4), " wynik AI:", round(ev, 4))

    envs.close()
    return net


def print_strategy(net, device):
    for soft in [False, True]:
        print()
        print("Miękkie ręce" if soft else "Twarde ręce")
        print("     " + " ".join(f"{'A' if d == 1 else d:>2}" for d in DEALER_CARDS))
        first = 13 if soft else 12
        for total in range(first, 21):
            row = ""
            for d in DEALER_CARDS:
                action = net_actions(net, np.array([[total, d, int(soft)]]), device)[0]
                row += f"{ACTION_NAMES[action]:>3}"
            print(f"{total:>4}" + row)


def load_model(device="cuda"):
    net = QNetwork()
    net.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    return net.to(device)


def main():
    if not torch.cuda.is_available():
        print("Błąd: CUDA niedostępna")
        return
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    print("Urządzenie:", torch.cuda.get_device_name(device))

    start = time.time()
    net = train(device)
    print("Czas treningu:", round(time.time() - start, 1), "s")

    os.makedirs("models", exist_ok=True)
    torch.save(net.state_dict(), MODEL_PATH)
    print("Zapisano sieć do", MODEL_PATH)

    print()
    print(f"{'strategia':<22}{'wynik':>9}{'wygrane':>10}{'remisy':>9}")
    for strategy in ["losowa", "jak krupier", "strategia podstawowa", "AI"]:
        ev, wins, draws = evaluate(strategy, EVAL_GAMES, net, device)
        print(f"{strategy:<22}{ev:>+9.4f}{wins:>10.1%}{draws:>9.1%}")
    # odchylenie wyniku jednego rozdania to ok. 0,95 stawki
    print(f"Błąd statystyczny wyniku: ok. ±{0.95 / EVAL_GAMES ** 0.5:.4f}. Mniejsze różnice mogą być przypadkowe.")

    print_strategy(net, device)


if __name__ == "__main__":
    main()
    # PyTorch 2.14 na Pythonie 3.15 wysypuje się przy zamykaniu
    sys.stdout.flush()
    os._exit(0)
