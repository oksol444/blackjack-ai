# blackjack-ai

AI grające w blackjacka. Zasady gry z biblioteki Gymnasium (`Blackjack-v1`), AI to sieć neuronowa uczona na GPU.

## Instalacja

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[dev]"
```

## Uruchomienie

```bash
pytest                              # testy
python -m blackjack_ai.train_gpu    # trening, ok. 2 min
```

Ustawienia treningu są na początku `train_gpu.py`. Sieć zapisuje się w `models/dqn.pt`.
