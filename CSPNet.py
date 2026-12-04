"""Train CSPNet with nested cross-validation or predict from a saved model."""

import argparse
from datetime import datetime
from itertools import product
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import CSPNet


TASK_COLUMNS = {"LAI": "LAI", "FVC": "FVC", "PH": "Height"}
TASK_NAMES = list(TASK_COLUMNS)
S2_COLUMNS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
GF3_COLUMNS = ["Sigma0_VV_", "Sigma0_VH_", "RSTI", "NDSTI"]
DROPOUT = 0.2
WEIGHT_DECAY = 1e-4
NIG_REG = 0.05
MIN_DELTA = 1e-5
SPLIT_SEED = 42
INNER_SEED = 1042
TRAIN_SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def nig_nll(y_true, gamma, v, alpha, beta):
    """Original NIG negative log-likelihood, before reduction."""
    y_diff = y_true - gamma
    phi = 2.0 * beta * (1.0 + v)
    theta = alpha * torch.log(phi + 1e-8)
    term1 = 0.5 * torch.log(torch.pi / (v + 1e-8))
    term2 = -theta
    term3 = (alpha + 0.5) * torch.log(y_diff.pow(2) * v + phi + 1e-8)
    term4 = torch.lgamma(alpha + 1e-8) - torch.lgamma(alpha + 0.5 + 1e-8)
    return term1 + term2 + term3 + term4


def total_nig_loss(y_true, gamma, v, alpha, beta, lambda_reg=NIG_REG):
    # Keep the source script's alpha-based evidence regularization unchanged.
    nll = nig_nll(y_true, gamma, v, alpha, beta)
    regularization = lambda_reg * torch.abs(y_true - gamma) * alpha
    return nll.mean() + regularization.mean()


def read_table(path):
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix.lower() == ".xlsx":
        frame = pd.read_excel(path, engine="openpyxl")
    else:
        raise ValueError("Use an .xlsx or .csv input file.")
    frame.columns = frame.columns.astype(str).str.strip()
    if frame.columns.duplicated().any():
        raise ValueError("Input contains duplicate column names.")
    return frame


def numeric_values(frame, columns):
    missing = [name for name in columns if name not in frame]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    values = frame[columns].to_numpy(dtype=np.float32)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Input must contain samples with finite numeric values.")
    return values


def load_training_data(frame):
    s2 = numeric_values(frame, S2_COLUMNS)
    gf3 = numeric_values(frame, GF3_COLUMNS)
    observed = numeric_values(frame, list(TASK_COLUMNS.values()))
    if np.any((observed[:, 1] < 0) | (observed[:, 1] > 1)):
        raise ValueError("FVC must be a proportion between 0 and 1.")
    return s2, gf3, observed


def prepare_split(s2, gf3, observed, train_idx, val_idx=None):
    """Fit all preprocessing parameters only on this training subset."""
    scaler_s2 = StandardScaler().fit(s2[train_idx])
    scaler_gf3 = StandardScaler().fit(gf3[train_idx])
    mean = observed[train_idx].mean(axis=0)
    scale = observed[train_idx].std(axis=0)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Every training target must have nonzero finite variance.")

    def tensors(indices):
        return (
            torch.as_tensor(scaler_s2.transform(s2[indices]), dtype=torch.float32),
            torch.as_tensor(scaler_gf3.transform(gf3[indices]), dtype=torch.float32),
            torch.as_tensor((observed[indices] - mean) / scale, dtype=torch.float32),
        )

    return {
        "train": tensors(train_idx),
        "val": tensors(val_idx) if val_idx is not None else None,
        "preprocessing": {
            "s2_features": S2_COLUMNS, "s2_mean": scaler_s2.mean_.tolist(),
            "s2_scale": scaler_s2.scale_.tolist(),
            "gf3_features": GF3_COLUMNS, "gf3_mean": scaler_gf3.mean_.tolist(),
            "gf3_scale": scaler_gf3.scale_.tolist(),
            "target_columns": list(TASK_COLUMNS.values()),
            "target_mean": mean.tolist(), "target_scale": scale.tolist(),
        },
    }


def fit_model(prepared, config, lr, batch_size, seed, epochs, patience, device):
    """Optimize summed NIG loss; select epochs by joint standardized MSE."""
    set_seed(seed)
    model = CSPNet(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    loader = DataLoader(
        TensorDataset(*prepared["train"]), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    train = tuple(x.to(device) for x in prepared["train"])
    val = prepared["val"]
    if val is not None:
        val = tuple(x.to(device) for x in val)
    best_loss, reference_loss = float("inf"), float("inf")
    best_epoch, reference_epoch, best_state, trigger_epoch = 0, 0, None, None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for xs2, xsar, target in loader:
            xs2, xsar, target = xs2.to(device), xsar.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(xs2, xsar)
            loss = sum(total_nig_loss(target[:, i], *out) for i, out in enumerate(outputs))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite NIG loss at epoch {epoch}.")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(target)

        model.eval()
        row = {"epoch": epoch, "train_nig_loss": loss_sum / len(train[0])}
        with torch.no_grad():
            for label, tensors in (("train", train), ("val", val)):
                if tensors is None:
                    continue
                outputs = model(tensors[0], tensors[1])
                predictions = torch.stack([out[0] for out in outputs], dim=1)
                task_mse = (predictions - tensors[2]).square().mean(dim=0)
                row[f"{label}_joint_mse"] = task_mse.sum().item()
                for task, value in zip(TASK_NAMES, task_mse.tolist()):
                    row[f"{label}_mse_{task}"] = value
        if not all(np.isfinite(value) for value in row.values()):
            raise FloatingPointError(f"Non-finite training metrics at epoch {epoch}.")
        history.append(row)

        if val is not None:
            score = row["val_joint_mse"]
            if score < best_loss:
                best_loss, best_epoch = score, epoch
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            if score < reference_loss - MIN_DELTA:
                reference_loss, reference_epoch = score, epoch
            if epoch - reference_epoch >= patience:
                trigger_epoch = epoch
                break

    if val is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs
    result = {
        "best_epoch": best_epoch, "best_val_joint_mse": best_loss if val is not None else None,
        "reference_epoch": reference_epoch if val is not None else None,
        "trigger_epoch": trigger_epoch, "last_epoch": history[-1]["epoch"],
    }
    return model, result, history


def predict_arrays(model, s2, gf3, preprocessing, device):
    """Return point predictions and NIG variances in original target units."""
    p = preprocessing
    xs2 = torch.as_tensor(
        (s2 - np.asarray(p["s2_mean"])) / np.asarray(p["s2_scale"]),
        dtype=torch.float32, device=device,
    )
    xsar = torch.as_tensor(
        (gf3 - np.asarray(p["gf3_mean"])) / np.asarray(p["gf3_scale"]),
        dtype=torch.float32, device=device,
    )
    model.eval()
    with torch.no_grad():
        outputs = model(xs2, xsar)
        gamma, v, alpha, beta = [
            torch.stack([out[j] for out in outputs], dim=1).cpu().numpy()
            for j in range(4)
        ]
    target_scale = np.asarray(p["target_scale"])
    beta = beta * target_scale ** 2
    result = {
        "prediction": gamma * target_scale + np.asarray(p["target_mean"]),
        "v": v, "alpha": alpha, "beta": beta,
        "aleatoric_variance": beta / (alpha - 1.0),
        "epistemic_variance": beta / (v * (alpha - 1.0)),
    }
    result["total_variance"] = result["aleatoric_variance"] + result["epistemic_variance"]
    if not all(np.isfinite(value).all() for value in result.values()):
        raise FloatingPointError("Non-finite NIG predictions or uncertainty.")
    return result


def task_metrics(observed, predicted):
    err = np.asarray(predicted, dtype=float) - np.asarray(observed, dtype=float)
    mse = np.mean(err ** 2, axis=0)
    rmse = np.sqrt(mse)
    variance = observed.var(axis=0, dtype=float)
    mean_abs = np.abs(observed.mean(axis=0, dtype=float))
    r2 = 1.0 - np.divide(mse, variance, out=np.full_like(mse, np.nan), where=variance > 0)
    rrmse = np.divide(100 * rmse, mean_abs, out=np.full_like(rmse, np.nan), where=mean_abs > 0)
    rpd = np.divide(np.sqrt(variance), rmse, out=np.full_like(rmse, np.nan), where=rmse > 0)
    covariance = ((observed - observed.mean(axis=0)) * (predicted - predicted.mean(axis=0))).mean(axis=0)
    corr_scale = np.sqrt(variance * predicted.var(axis=0))
    correlation = np.divide(covariance, corr_scale, out=np.full_like(rmse, np.nan), where=corr_scale > 0)
    return [
        {"task": task, "r2": r2[i], "rmse": rmse[i], "mae": np.abs(err).mean(axis=0)[i],
         "rrmse_percent": rrmse[i], "rpd": rpd[i], "correlation": correlation[i]}
        for i, task in enumerate(TASK_NAMES)
    ]


def prediction_frame(result, tasks):
    return pd.DataFrame({
        f"{task}_{name}": values[:, i]
        for i, task in enumerate(tasks) for name, values in result.items()
    })


def make_demo_data():
    """Synthetic data solely for testing the complete execution path."""
    rng = np.random.default_rng(42)
    s2, gf3 = rng.normal(size=(60, 10)), rng.normal(size=(60, 4))
    lai = 3 + 0.4 * s2[:, 0] + 0.3 * gf3[:, 0] + rng.normal(0, 0.05, 60)
    fvc = 1 / (1 + np.exp(-(0.4 * s2[:, 1] + 0.3 * gf3[:, 1])))
    height = 2 + 0.2 * s2[:, 2] + 0.1 * gf3[:, 2] + rng.normal(0, 0.02, 60)
    return pd.DataFrame(np.column_stack((s2, gf3, lai, fvc, height)),
                        columns=S2_COLUMNS + GF3_COLUMNS + list(TASK_COLUMNS.values()))


def run_training(args, device):
    frame = make_demo_data() if args.command == "demo" else read_table(args.data)
    s2, gf3, observed = load_training_data(frame)
    smallest_development = len(frame) - int(np.ceil(len(frame) / args.outer_folds))
    if len(frame) < args.outer_folds or smallest_development < args.inner_folds:
        raise ValueError("Not enough samples for the requested outer and inner folds.")
    if smallest_development - int(np.ceil(smallest_development / args.inner_folds)) < 2:
        raise ValueError("Each inner training subset must contain at least two samples.")

    run_dir = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    weights_dir = run_dir / "checkpoints"
    weights_dir.mkdir(parents=True, exist_ok=False)
    settings = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    settings.update({"device_used": str(device), "dropout": DROPOUT, "weight_decay": WEIGHT_DECAY,
                     "nig_regularization": NIG_REG, "min_delta": MIN_DELTA,
                     "split_seed": SPLIT_SEED, "inner_seed": INNER_SEED, "train_seed": TRAIN_SEED})
    (run_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    if args.command == "demo":
        frame.to_csv(run_dir / "synthetic_demo_data.csv", index=False)

    grid = list(product(args.s2_hidden, args.gf3_hidden, args.learning_rates))
    print(f"CSPNet | samples={len(frame)} | device={device} | outer x inner="
          f"{args.outer_folds} x {args.inner_folds} | candidates={len(grid)}", flush=True)
    print(f"Output: {run_dir}", flush=True)
    candidate_rows, inner_rows, selected_rows, history_rows, metric_rows, split_rows = [], [], [], [], [], []
    oof = {}
    fold_ids = np.zeros(len(frame), dtype=int)
    coverage = np.zeros(len(frame), dtype=int)
    outer = KFold(args.outer_folds, shuffle=True, random_state=SPLIT_SEED)

    for fold, (development_idx, test_idx) in enumerate(outer.split(s2), 1):
        inner = KFold(args.inner_folds, shuffle=True, random_state=INNER_SEED + fold)
        inner_data = []
        for inner_fold, (train_pos, val_pos) in enumerate(inner.split(development_idx), 1):
            train_idx, val_idx = development_idx[train_pos], development_idx[val_pos]
            prep = prepare_split(s2, gf3, observed, train_idx, val_idx)
            seed = TRAIN_SEED + (fold - 1) * args.inner_folds + inner_fold - 1
            inner_data.append((inner_fold, prep, seed))
            for role, indices in (("inner_train", train_idx), ("inner_validation", val_idx)):
                split_rows.extend({"outer_fold": fold, "inner_fold": inner_fold,
                                   "source_row": int(i) + 2, "role": role} for i in indices)
        for role, indices in (("outer_development", development_idx), ("outer_test", test_idx)):
            split_rows.extend({"outer_fold": fold, "inner_fold": None,
                               "source_row": int(i) + 2, "role": role} for i in indices)

        best_key, winner = None, None
        for candidate_id, (s2_width, gf3_width, lr) in enumerate(grid, 1):
            config = dict(s2_dim=len(S2_COLUMNS), gf3_dim=len(GF3_COLUMNS), s2_hidden=s2_width,
                          gf3_hidden=gf3_width, num_tasks=len(TASK_NAMES), dropout=DROPOUT)
            results, histories = [], []
            for inner_fold, prepared, seed in inner_data:
                model, result, history = fit_model(
                    prepared, config, lr, args.batch_size, seed, args.max_epochs, args.patience, device,
                )
                results.append(result)
                inner_rows.append({"outer_fold": fold, "candidate": candidate_id,
                                   "inner_fold": inner_fold, "seed": seed, **result})
                histories.extend({"outer_fold": fold, "candidate": candidate_id,
                                  "inner_fold": inner_fold, "stage": "inner", **row} for row in history)
                del model
            losses = [row["best_val_joint_mse"] for row in results]
            epochs = [row["best_epoch"] for row in results]
            score, epoch_sd = float(np.mean(losses)), float(np.std(epochs, ddof=1))
            candidate_rows.append({"outer_fold": fold, "candidate": candidate_id,
                                   "s2_hidden": s2_width, "gf3_hidden": gf3_width, "lr": lr,
                                   "mean_joint_validation_mse": score,
                                   "sd_joint_validation_mse": float(np.std(losses, ddof=1)),
                                   "epoch_sd": epoch_sd, "inner_best_epochs": json.dumps(epochs)})
            key = (score, epoch_sd, candidate_id)
            if best_key is None or key < best_key:
                best_key = key
                winner = {"candidate": candidate_id, "config": config, "lr": lr,
                          "epochs": epochs, "histories": histories, "score": score}
            print(f"Outer {fold}/{args.outer_folds} | candidate {candidate_id}/{len(grid)} | "
                  f"S2/SAR={s2_width}/{gf3_width} | lr={lr:g} | inner MSE={score:.6f}", flush=True)

        refit_epochs = int(np.median(winner["epochs"]))
        refit_seed = TRAIN_SEED + args.outer_folds * args.inner_folds + fold - 1
        prepared = prepare_split(s2, gf3, observed, development_idx)
        model, _, history = fit_model(
            prepared, winner["config"], winner["lr"], args.batch_size,
            refit_seed, refit_epochs, args.patience, device,
        )
        history_rows.extend(winner["histories"])
        history_rows.extend({"outer_fold": fold, "candidate": winner["candidate"],
                             "inner_fold": None, "stage": "refit", **row} for row in history)
        result = predict_arrays(model, s2[test_idx], gf3[test_idx], prepared["preprocessing"], device)
        if not oof:
            oof = {name: np.full((len(frame), len(TASK_NAMES)), np.nan) for name in result}
        for name, values in result.items():
            oof[name][test_idx] = values
        fold_ids[test_idx], coverage[test_idx] = fold, coverage[test_idx] + 1

        checkpoint = {
            "model_type": "CSPNet", "model_config": winner["config"],
            "state_dict": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
            "tasks": TASK_NAMES, "preprocessing": prepared["preprocessing"],
            "outer_fold": fold, "candidate": winner["candidate"], "lr": winner["lr"],
            "batch_size": args.batch_size, "optimizer": "AdamW", "weight_decay": WEIGHT_DECAY,
            "nig_regularization": NIG_REG, "refit_epochs": refit_epochs, "training_seed": refit_seed,
            "inner_best_epochs": winner["epochs"], "inner_validation_mse": winner["score"],
            "development_indices": development_idx.tolist(), "test_indices": test_idx.tolist(),
        }
        torch.save(checkpoint, weights_dir / f"CSPNet_fold_{fold}.pt")
        selected_rows.append({"outer_fold": fold, "candidate": winner["candidate"],
                              **winner["config"], "lr": winner["lr"], "refit_epochs": refit_epochs,
                              "inner_best_epochs": json.dumps(winner["epochs"]),
                              "inner_validation_mse": winner["score"]})
        scores = task_metrics(observed[test_idx], result["prediction"])
        metric_rows.extend({"fold": fold, **row} for row in scores)
        print("  Test: " + " | ".join(f"{row['task']} RMSE={row['rmse']:.4f}, R2={row['r2']:.4f}"
                                           for row in scores), flush=True)
        del model
        # Save search and split records after every completed outer fold.
        for name, rows in (("candidates", candidate_rows), ("inner_results", inner_rows),
                           ("selected_configs", selected_rows), ("history", history_rows),
                           ("splits", split_rows)):
            pd.DataFrame(rows).to_csv(run_dir / f"{name}.csv", index=False)

    if not np.all(coverage == 1) or not all(np.isfinite(value).all() for value in oof.values()):
        raise RuntimeError("OOF predictions must cover each sample exactly once and be finite.")
    table = prediction_frame(oof, TASK_NAMES)
    table.insert(0, "outer_fold", fold_ids)
    table.insert(0, "source_row", np.arange(len(frame)) + 2)
    for i, task in enumerate(TASK_NAMES):
        table[f"{task}_observed"] = observed[:, i]
    table.to_csv(run_dir / "oof_predictions.csv", index=False)
    fold_metrics = pd.DataFrame(metric_rows)
    metric_rows.extend({"fold": "pooled_OOF", **row} for row in task_metrics(observed, oof["prediction"]))
    pd.DataFrame(metric_rows).to_csv(run_dir / "metrics.csv", index=False)
    summary = fold_metrics.groupby("task", sort=False).agg({
        metric: ["mean", "std"] for metric in ["r2", "rmse", "mae", "rrmse_percent", "rpd", "correlation"]
    })
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.to_csv(run_dir / "fold_metric_summary.csv")
    print(f"Completed. Models, OOF predictions, metrics and training records: {run_dir}", flush=True)
    return run_dir


def run_prediction(args, device):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["model_type"] != "CSPNet":
        raise ValueError("Expected a checkpoint produced by this CSPNet implementation.")
    model = CSPNet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    frame = read_table(args.data)
    p = checkpoint["preprocessing"]
    result = predict_arrays(model, numeric_values(frame, p["s2_features"]),
                            numeric_values(frame, p["gf3_features"]), p, device)
    table = prediction_frame(result, checkpoint["tasks"])
    table.insert(0, "source_row", np.arange(len(frame)) + 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Predictions: {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "demo"):
        demo = command == "demo"
        sub = commands.add_parser(command, help="Synthetic smoke run" if demo else "Nested CV training")
        if not demo:
            sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--output", type=Path, default=Path("runs") / command)
        sub.add_argument("--max-epochs", type=int, default=3 if demo else 500)
        sub.add_argument("--patience", type=int, default=2 if demo else 50)
        sub.add_argument("--outer-folds", type=int, default=3 if demo else 5)
        sub.add_argument("--inner-folds", type=int, default=2 if demo else 5)
        sub.add_argument("--s2-hidden", type=int, nargs="+", default=[8] if demo else [8, 16, 32, 64])
        sub.add_argument("--gf3-hidden", type=int, nargs="+", default=[8] if demo else [8, 16, 32, 64])
        sub.add_argument("--learning-rates", type=float, nargs="+", default=[1e-3] if demo else [1e-3, 2e-3, 3e-3])
        sub.add_argument("--batch-size", type=int, default=32)
    sub = commands.add_parser("predict", help="Predict with a saved fold checkpoint")
    sub.add_argument("--data", type=Path, required=True)
    sub.add_argument("--checkpoint", type=Path, required=True)
    sub.add_argument("--output", type=Path, required=True)
    for sub in commands.choices.values():
        sub.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        sub.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.command != "predict":
        if min(args.max_epochs, args.patience, args.batch_size) < 1:
            parser.error("Epoch, patience and batch size must be positive.")
        if min(args.outer_folds, args.inner_folds) < 2:
            parser.error("Outer and inner fold counts must be at least 2.")
        if min(args.s2_hidden + args.gf3_hidden) < 1:
            parser.error("Hidden dimensions must be positive.")
        if any(not np.isfinite(lr) or lr <= 0 for lr in args.learning_rates):
            parser.error("Learning rates must be finite and positive.")
        if len(list(product(args.s2_hidden, args.gf3_hidden, args.learning_rates))) != len(
            set(product(args.s2_hidden, args.gf3_hidden, args.learning_rates))
        ):
            parser.error("Hyperparameter candidates must be unique.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu or auto.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(args.threads)
    if args.command == "predict":
        run_prediction(args, device)
    else:
        run_training(args, device)


if __name__ == "__main__":
    main()
