import random

def generate_pairs(modulus, train_fraction=0.5, seed=42):
    random.seed(seed)

    pairs = [
        {
            "pair": (a, b),
            "res": (a + b) % modulus,
        }
        for a in range(modulus)
        for b in range(modulus)
    ]

    random.shuffle(pairs)
    split = int(len(pairs) * train_fraction)

    train_data = pairs[:split]
    test_data = pairs[split:]
    return train_data, test_data