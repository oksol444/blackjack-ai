import gymnasium as gym

STAND = 0
HIT = 1
ACTION_NAMES = {STAND: "S", HIT: "H"}


# Wiele stołów naraz, po końcu rozdania stół od razu rozdaje nowe
def make_env(tables, seed):
    envs = gym.make_vec(
        "Blackjack-v1",
        num_envs=tables,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
        natural=True,
        # Bez tego blackjack płaci 1:1 zamiast 3:2
        sab=False,
    )
    obs, _ = envs.reset(seed=seed)
    return envs, obs
