"""Command-line interface.
    python -m cricket_shots.cli train --model cnn_gru
    python -m cricket_shots.cli train --model all --smoke-test
    python -m cricket_shots.cli evaluate --model-path artifacts/models/lrcn__....h5
    python -m cricket_shots.cli predict --model-path artifacts/models/lrcn__....h5 --video clip.mp4
"""
from __future__ import annotations

import argparse
import sys

from .config import DEFAULT_CONFIG, Config
from .models.registry import list_models


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cricket-shots", description=__doc__)
    parser.add_argument("--dataset-dir", default=DEFAULT_CONFIG.dataset_dir, help="Path to the dataset")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train", help="Train one or all models")
    train_p.add_argument("--model", choices=list_models() + ["all"], default="all")
    train_p.add_argument("--epochs", type=int, default=None, help="Override epochs from the registry")
    train_p.add_argument("--batch-size", type=int, default=None)
    train_p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Train on a tiny synthetic in-memory dataset instead of reading from --dataset-dir. "
        "Useful for verifying every model builds/trains/saves without needing the real dataset.",
    )

    eval_p = subparsers.add_parser("evaluate", help="Evaluate a saved model")
    eval_p.add_argument("--model-path", required=True)
    eval_p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Evaluate against a tiny synthetic dataset instead of reading from --dataset-dir.",
    )

    pred_p = subparsers.add_parser("predict", help="Classify a single video clip")
    pred_p.add_argument("--model-path", required=True)
    pred_p.add_argument("--video", required=True)

    return parser


def _get_dataset(cfg: Config, smoke_test: bool):
    from . import data

    if smoke_test:
        features, labels = data.make_synthetic_dataset(cfg, videos_per_class=4)
        return data.train_test_split_dataset(features, labels, cfg)

    features, labels, _paths = data.create_dataset(cfg)
    return data.train_test_split_dataset(features, labels, cfg)


def cmd_train(args) -> int:
    from .models.registry import list_models
    from .train import train_model

    cfg = Config(dataset_dir=args.dataset_dir)
    features_train, features_test, labels_train, labels_test = _get_dataset(cfg, args.smoke_test)

    models_to_train = list_models() if args.model == "all" else [args.model]
    for model_name in models_to_train:
        print(f"\n=== Training {model_name} ===")
        result = train_model(
            model_name,
            features_train,
            labels_train,
            features_test,
            labels_test,
            cfg=cfg,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        print(f"{model_name}: loss={result.eval_loss:.4f} accuracy={result.eval_accuracy:.4f}")
        print(f"Saved to {result.model_path}")
    return 0


def cmd_evaluate(args) -> int:
    from .evaluate import evaluate_model, load_model

    cfg = Config(dataset_dir=args.dataset_dir)
    _f_train, features_test, _l_train, labels_test = _get_dataset(cfg, args.smoke_test)
    model = load_model(args.model_path)
    loss, accuracy = evaluate_model(model, features_test, labels_test)
    print(f"loss={loss:.4f} accuracy={accuracy:.4f}")
    return 0


def cmd_predict(args) -> int:
    from .evaluate import load_model
    from .predict import predict_single_action

    cfg = Config(dataset_dir=args.dataset_dir)
    model = load_model(args.model_path)
    result = predict_single_action(args.video, model, cfg)
    print(f"Predicted: {result['class_name']} (confidence={result['confidence']:.4f})")
    return 0


def main(argv=None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        return cmd_train(args)
    if args.command == "evaluate":
        return cmd_evaluate(args)
    if args.command == "predict":
        return cmd_predict(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
