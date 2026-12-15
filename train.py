import argparse
import csv
import itertools
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from data import generate_pairs
from model import OneLayerTransformer


@dataclass(frozen=True)
class ExperimentConfig:
    modulus: int = 97
    train_fraction: float = 0.5
    data_seed: int = 42
    model_seed: int = 42
    d_model: int = 128
    n_heads: int = 4
    dropout: float = 0.0
    learning_rate: float = 1e-3
    weight_decay: float = 1.0
    batch_size: int = 256
    epochs: int = 100


def to_pairs_and_targets(items, device):
    pairs = torch.tensor(
        [[item["pair"][0], item["pair"][1]] for item in items],
        dtype=torch.long,
        device=device,
    )
    targets = torch.tensor(
        [item["res"] for item in items],
        dtype=torch.long,
        device=device,
    )
    return pairs, targets


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, pairs, targets, loss_function):
    model.eval()
    with torch.no_grad():
        logits = model(pairs)
        loss = loss_function(logits, targets).item()
        predictions = logits.argmax(dim=-1)
        accuracy = (predictions == targets).float().mean().item()
    return loss, accuracy, logits, predictions


def train_one(config, device, metric_interval=10):
    set_seed(config.model_seed)
    train_data, test_data = generate_pairs(
        modulus=config.modulus,
        train_fraction=config.train_fraction,
        seed=config.data_seed,
    )

    train_pairs, train_targets = to_pairs_and_targets(train_data, device)
    test_pairs, test_targets = to_pairs_and_targets(test_data, device)

    model = OneLayerTransformer(
        modulus=config.modulus,
        d_model=config.d_model,
        n_heads=config.n_heads,
        dropout=config.dropout,
    ).to(device)

    loss_function = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    rows = []
    for epoch in range(1, config.epochs + 1):
        indices = torch.randperm(len(train_pairs), device=device)
        model.train()

        for start in range(0, len(indices), config.batch_size):
            batch_indices = indices[start:start + config.batch_size]
            logits = model(train_pairs[batch_indices])
            loss = loss_function(logits, train_targets[batch_indices])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch == 1 or epoch % metric_interval == 0 or epoch == config.epochs:
            train_loss, train_accuracy, _, _ = evaluate(
                model, train_pairs, train_targets, loss_function
            )
            test_loss, test_accuracy, _, _ = evaluate(
                model, test_pairs, test_targets, loss_function
            )

            rows.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
                **asdict(config),
            })

    _, _, test_logits, test_predictions = evaluate(
        model, test_pairs, test_targets, loss_function
    )
    return rows, test_pairs, test_targets, test_predictions, test_logits


def write_csv(rows, output_file):
    if not rows:
        return

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Run modular-addition experiments")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[1e-3])
    parser.add_argument("--weight-decays", type=float, nargs="+", default=[1.0])
    parser.add_argument("--train-fractions", type=float, nargs="+", default=[0.5])
    parser.add_argument("--d-models", type=int, nargs="+", default=[128])
    parser.add_argument("--output", default="figures/experiment_metrics.csv")
    parser.add_argument("--metric-interval", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = []

    sweep = itertools.product(
        args.learning_rates,
        args.weight_decays,
        args.train_fractions,
        args.d_models,
    )

    for run_number, values in enumerate(sweep, start=1):
        learning_rate, weight_decay, train_fraction, d_model = values
        config = ExperimentConfig(
            train_fraction=train_fraction,
            d_model=d_model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            epochs=args.epochs,
        )

        rows, test_pairs, test_targets, predictions, _ = train_one(
            config, device, args.metric_interval
        )
        all_rows.extend(rows)

        final_row = rows[-1]
        print(
            f"Run {run_number}: lr={learning_rate}, weight_decay={weight_decay}, "
            f"train_fraction={train_fraction}, d_model={d_model} | "
            f"test_loss={final_row['test_loss']:.4f}, "
            f"test_accuracy={final_row['test_accuracy']:.2%}"
        )

        for index in range(min(10, len(test_pairs))):
            a, b = test_pairs[index].detach().cpu().tolist()
            predicted = predictions[index].item()
            expected = test_targets[index].item()
            print(
                f"  {a} + {b} mod {config.modulus} "
                f"=> predicted {predicted}, expected {expected}"
            )

    write_csv(all_rows, args.output)
    print(f"Metrics written to {args.output}")


if __name__ == "__main__":
    main()
