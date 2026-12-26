"""CPU lab for low-rank adaptation of a frozen bigram language model."""
import argparse
from pathlib import Path
import numpy as np

BASE = ("red car stops . green boat goes . yellow train moves . " * 20).split()
TARGET = ("red train moves . green car stops . yellow boat goes . " * 10).split()
VOCAB = sorted(set(BASE))


def pairs(words):
    ids = np.array([VOCAB.index(t) for t in words])
    return ids[:-1], ids[1:]


def frozen_weights():
    counts = np.ones((len(VOCAB), len(VOCAB)))
    np.add.at(counts, pairs(BASE), 1)
    return np.log(counts)


def objective(logits, data):
    x, y = pairs(data)
    scores = logits[x]
    scores -= scores.max(axis=1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(x)), y]).mean()
    probs[np.arange(len(x)), y] -= 1
    gradient = np.zeros_like(logits)
    np.add.at(gradient, x, probs / len(x))
    return float(loss), gradient


def train(base, rank=2, steps=350):
    if not 0 < rank < len(VOCAB) or steps < 1:
        raise ValueError("Choose a positive small rank and at least one step")
    a = np.random.default_rng(42).normal(0, .1, (len(VOCAB), rank))
    b = np.zeros((rank, len(VOCAB)))
    for _ in range(steps):
        _, grad = objective(base + a @ b, TARGET)
        a, b = a - grad @ b.T, b - a.T @ grad
    return a, b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    base = frozen_weights()
    a, b = train(base, args.rank)
    adapted = base + a @ b
    print(f"Trainable scalars: {a.size + b.size}. Frozen scalars: {base.size}.")
    for label, data in [("Target", TARGET), ("Original", BASE)]:
        print(f"{label} loss: {objective(base, data)[0]:.4f} -> {objective(adapted, data)[0]:.4f}")
    if args.save:
        with args.save.open("xb") as f:
            np.savez(f, a=a, b=b, vocab=VOCAB)
