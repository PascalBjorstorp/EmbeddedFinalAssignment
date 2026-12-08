"""Evaluate feature variants with whole acquisition sessions held out.

Each session without training-only recordings is tested as one outer fold.
Validation is split by recording only among the other sessions. Test metrics
are pooled over held-out sessions, which may contain different class subsets.

Run with: python cnn_feature_session_holdout.py --epochs 60
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

import cnn_mlp as base
import cnn_feature_experiments as feature_experiments
from Data_extraction import CLASSES, load_data, ORIGINAL_DATA_PATH


OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "pytorch" / "feature_session_holdout"
DEFAULT_FEATURES = ("raw", "magnitude", "all")


def present_class_macro_f1(confusion):
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1)
    present = support > 0
    precision = true_positive / np.maximum(confusion.sum(axis=0), 1)
    recall = true_positive / np.maximum(support, 1)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    return float(f1[present].mean())


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate feature variants with whole-session test folds.")
    parser.add_argument("--epochs", type=int, default=base.EPOCHS,
                        help="Maximum epochs per feature and session fold.")
    parser.add_argument("--features", nargs="+", choices=feature_experiments.FEATURES,
                        default=list(DEFAULT_FEATURES),
                        help="Feature variants to compare; defaults to raw, magnitude, and all.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; max epochs/fold: {args.epochs}")
    print(f"Feature variants: {', '.join(args.features)}")

    print("Original-only session holdout: using prefit A/S here would leak held-out sessions. Refit generators per fold to include them.")
    recordings, labels, metadata = load_data(
        mode=base.TRAINING_MODE, split=None, return_metadata=True, dataset_path=ORIGINAL_DATA_PATH)
    labels = np.asarray(labels, dtype=np.int32)
    class_names = [name for name, _ in sorted(CLASSES.items(), key=lambda item: item[1])]
    sessions = np.asarray(metadata["sessions"])
    session_names = np.unique(sessions)
    training_only_sessions = set(sessions[metadata["training_only"]].tolist())
    test_sessions = [session for session in session_names
                     if session not in training_only_sessions]
    if not test_sessions:
        raise ValueError("No complete sessions are eligible for held-out testing.")

    aggregate_confusions = {
        name: np.zeros((len(class_names), len(class_names)), dtype=np.int64)
        for name in args.features
    }
    aggregate_test_loss = dict.fromkeys(args.features, 0.0)
    aggregate_test_count = dict.fromkeys(args.features, 0)
    fold_results = []
    curve_dir = OUTPUT_DIR / "training_curves"
    history_dir = OUTPUT_DIR / "training_histories"
    fold_confusion_dir = OUTPUT_DIR / "fold_confusion_matrices"
    curve_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)
    fold_confusion_dir.mkdir(parents=True, exist_ok=True)

    print(f"Holding out {len(test_sessions)} eligible sessions; "
          f"{len(training_only_sessions)} sessions containing training-only data stay in train.")
    for fold_number, held_session in enumerate(test_sessions):
        fold_seed = base.SEED + fold_number
        test_all_modes = np.flatnonzero(sessions == held_session)
        remaining = np.flatnonzero(sessions != held_session)
        inner_train, val_local, inner_test = feature_experiments.split_recordings_for_seed(
            labels[remaining], metadata["recording_ids"][remaining],
            metadata["training_only"][remaining], fold_seed)
        train_idx = remaining[np.concatenate((inner_train, inner_test))]
        val_idx = remaining[val_local]
        val_idx = val_idx[
            metadata["preprocessing_modes"][val_idx] == base.VALIDATION_MODE]
        test_idx = test_all_modes[
            metadata["preprocessing_modes"][test_all_modes] == base.VALIDATION_MODE]
        if not np.array_equal(np.unique(labels[train_idx]), np.arange(len(class_names))):
            raise ValueError(f"Training data lacks a class when holding out {held_session}.")
        if not np.array_equal(np.unique(labels[val_idx]), np.arange(len(class_names))):
            raise ValueError(f"Validation data lacks a class when holding out {held_session}.")
        if len(test_idx) == 0:
            raise ValueError(f"No {base.VALIDATION_MODE} test recordings in {held_session}.")
        if held_session in set(sessions[train_idx]) or held_session in set(sessions[val_idx]):
            raise AssertionError(f"Held-out session {held_session} leaked into training or validation.")

        X_train, y_train, contexts = base.make_dataset(
            recordings, labels, train_idx, return_context=True)
        X_val, y_val = base.make_dataset(recordings, labels, val_idx)
        X_test, y_test = base.make_dataset(recordings, labels, test_idx)
        mean = X_train.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
        std = X_train.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        X_train = (X_train - mean) / std
        X_val = (X_val - mean) / std
        X_test = (X_test - mean) / std
        statistics_mean, statistics_std = feature_experiments.fit_statistics_normalization(X_train)
        train_data = base.make_training_data(X_train, y_train, contexts, mean, std, metadata, train_idx)
        val_loader = base.make_loader(X_val, y_val)
        test_loader = base.make_loader(X_test, y_test)
        train_sessions = sorted(set(sessions[train_idx].tolist()))

        print(f"\nFold {fold_number + 1}/{len(test_sessions)}: test session {held_session}; "
              f"{len(X_train)} train, {len(X_val)} validation, {len(X_test)} test windows")
        for name in args.features:
            feature_mode = feature_experiments.FEATURES[name]
            run_name = f"{name}_fold_{fold_number + 1}"
            result, state, history = feature_experiments.train_feature_model(
                name, feature_mode, train_data, val_loader, X_train.shape[-1],
                len(class_names), statistics_mean, statistics_std,
                device, args.epochs, fold_seed)
            model = feature_experiments.FeatureCNN(
                X_test.shape[-1], len(class_names), feature_mode,
                statistics_mean, statistics_std).to(device)
            model.load_state_dict(state)
            test_loss, test_accuracy, _, confusion = feature_experiments.evaluate(
                model, test_loader, nn.CrossEntropyLoss(), device, len(class_names))
            aggregate_confusions[name] += confusion
            aggregate_test_loss[name] += test_loss * len(y_test)
            aggregate_test_count[name] += len(y_test)
            row = {
                "fold": fold_number + 1,
                "seed": fold_seed,
                "test_session": held_session,
                "train_sessions": len(train_sessions),
                "test_recordings": len(y_test),
                "name": name,
                "features": result["features"],
                "parameters": result["parameters"],
                "best_epoch": result["best_epoch"],
                "val_loss": result["val_loss"],
                "val_accuracy": result["val_accuracy"],
                "val_macro_f1": result["val_macro_f1"],
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
                "test_macro_f1_present_classes": present_class_macro_f1(confusion),
                "seconds": result["seconds"],
            }
            fold_results.append(row)
            feature_experiments.save_training_curves(
                run_name, history, curve_dir / f"{run_name}.png")
            np.savez(history_dir / f"{run_name}.npz", **history)
            feature_experiments.save_confusion_matrix(
                confusion, class_names,
                fold_confusion_dir / f"{run_name}.png")
            print(f"  {name}: test accuracy={test_accuracy:.2%}, "
                  f"present-class macro-F1={row['test_macro_f1_present_classes']:.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_fields = tuple(fold_results[0])
    with (OUTPUT_DIR / "session_fold_results.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fold_fields)
        writer.writeheader()
        writer.writerows(fold_results)

    summary = []
    for name in args.features:
        rows = [row for row in fold_results if row["name"] == name]
        confusion = aggregate_confusions[name]
        test_accuracy, test_macro_f1 = feature_experiments.metrics_from_confusion(confusion)
        if np.any(confusion.sum(axis=1) == 0):
            raise ValueError(f"Pooled held-out sessions do not cover every class for {name}.")
        summary.append({
            "name": name,
            "features": rows[0]["features"],
            "held_out_sessions": len(test_sessions),
            "test_recordings": int(confusion.sum()),
            "val_accuracy_mean": float(np.mean([row["val_accuracy"] for row in rows])),
            "val_accuracy_std": float(np.std([row["val_accuracy"] for row in rows], ddof=1)),
            "val_macro_f1_mean": float(np.mean([row["val_macro_f1"] for row in rows])),
            "val_macro_f1_std": float(np.std([row["val_macro_f1"] for row in rows], ddof=1)),
            "test_loss_pooled": aggregate_test_loss[name] / aggregate_test_count[name],
            "test_accuracy_pooled": test_accuracy,
            "test_macro_f1_pooled": test_macro_f1,
            "parameters_mean": float(np.mean([row["parameters"] for row in rows])),
        })
        feature_experiments.save_confusion_matrix(
            confusion, class_names, OUTPUT_DIR / f"{name}_pooled_test_confusion.png")

    summary_fields = tuple(summary[0])
    with (OUTPUT_DIR / "session_holdout_summary.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)
    np.savez(OUTPUT_DIR / "session_folds.npz",
             test_sessions=np.asarray(test_sessions),
             classes=np.asarray(class_names))

    print("\nPooled whole-session test results:")
    for row in summary:
        print(f"{row['name']}: accuracy={row['test_accuracy_pooled']:.2%}, "
              f"macro-F1={row['test_macro_f1_pooled']:.4f}, "
              f"n={row['test_recordings']}")
    print(f"Saved fold results, pooled summary, curves and confusion matrices to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()