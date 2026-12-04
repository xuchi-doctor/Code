# -*- coding: utf-8 -*-
"""CSPNet。
"""

from __future__ import annotations

import hashlib
import os
import random
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
torch.set_num_threads(int(os.environ.get("CSPNET_TORCH_THREADS", "1")))

# =============================================================================
# NIG 证据回归（EDL for Regression）
# =============================================================================
class NIGRegressionHead(nn.Module):
    """NIG 证据回归头，替代原单值输出 head"""

    def __init__(self, in_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(in_dim // 2, 32)
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, 4)  # gamma, log_v, log_alpha, log_beta
        )

    def forward(self, h):
        out = self.fc(h)
        gamma = out[:, 0]
        log_v = out[:, 1]
        log_alpha = out[:, 2]
        log_beta = out[:, 3]
        v = F.softplus(log_v) + 1e-6
        alpha = F.softplus(log_alpha) + 1.0 + 1e-6
        beta = F.softplus(log_beta) + 1e-6
        return gamma, v, alpha, beta

def nig_nll(y_true, gamma, v, alpha, beta):
    """NIG 负对数似然"""
    y_diff = y_true - gamma
    Phi = 2.0 * beta * (1.0 + v)
    Theta = alpha * torch.log(Phi + 1e-8)
    term1 = 0.5 * torch.log(torch.pi / (v + 1e-8))
    term2 = -Theta
    term3 = (alpha + 0.5) * torch.log(y_diff.pow(2) * v + Phi + 1e-8)
    term4 = torch.lgamma(alpha + 1e-8) - torch.lgamma(alpha + 0.5 + 1e-8)
    return term1 + term2 + term3 + term4

def nig_regularization(y_true, gamma, v, alpha, beta, lambda_reg=0.01):
    """证据正则：预测错还高证据 → 重罚"""
    error = torch.abs(y_true - gamma)
    evidence = alpha
    return lambda_reg * error * evidence

def total_nig_loss(y_true, gamma, v, alpha, beta, lambda_reg=0.01):
    """复合损失 = NLL + 证据正则"""
    nll = nig_nll(y_true, gamma, v, alpha, beta)
    reg = nig_regularization(y_true, gamma, v, alpha, beta, lambda_reg)
    return nll.mean() + reg.mean()

def decompose_uncertainty(v, alpha, beta):
    """逐样本 NIG 方差分解：U_aleatoric=beta/(alpha-1)，U_epistemic=beta/[v(alpha-1)]，U_total=两者之和。"""
    aleatoric = beta / (alpha - 1.0)
    epistemic = beta / (v * (alpha - 1.0))
    total = aleatoric + epistemic
    return total, aleatoric, epistemic

# =============================================================================
# 1. 配置：默认值按本轮确认方案设置；环境变量可覆盖路径和计算规模
# =============================================================================
TASK_COLUMNS = {"LAI": "LAI", "FVC": "FVC", "PH": "Height"}
TASK_NAMES = list(TASK_COLUMNS)
TASK_UNITS = {"LAI": "", "FVC": "", "PH": "m"}
S2_COLUMNS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
GF3_COLUMNS = ["Sigma0_VV_", "Sigma0_VH_", "RSTI", "NDSTI"]

INPUT_FILE = Path(os.environ.get("CSPNET_INPUT_FILE", r"C:\Users\Administrator\Desktop\WDP\2021-2022youyi.xlsx"))
OUTPUT_ROOT = Path(
    os.environ.get("CSPNET_OUTPUT_DIR", r"D:\1 2025年博士学习\12 paper\投稿\拒稿重投\python\CSPNet"))

BATCH_SIZES = [32]
S2_DIMS = [32, 64]
GF3_DIMS = [8, 16]
S2_FIRST_WIDTHS = [32]
GF3_FIRST_WIDTHS = [32]
HEAD_WIDTHS = [32]
LEARNING_RATES = [1e-3, 2e-3, 3e-3]

DROPOUT = 0.2
WEIGHT_DECAY = 1e-4
MAX_EPOCH = int(os.environ.get("CSPNET_MAX_EPOCH", "500"))
PATIENCE = int(os.environ.get("CSPNET_PATIENCE", "50"))
MIN_DELTA = 1e-5
SPLIT_SEED = 42
INNER_SEED = 1042
TRAIN_SEED = 42

# 候选组合数量由上述候选列表的笛卡尔积决定；测试时可设置 CSPNET_FAST_TEST=1。
if os.environ.get("CSPNET_FAST_TEST", "0") == "1":
    S2_DIMS = [8]
    GF3_DIMS = [8]
    LEARNING_RATES = [1e-3]
    MAX_EPOCH = min(MAX_EPOCH, 3)
    PATIENCE = min(PATIENCE, 1)

PROPOSED = "CSPNet"
FUSIONS = {
    PROPOSED: "Concat 后乘任务专属 Sigmoid 模态门控",
}

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

# =============================================================================
# 2. CSPNet 模型主体：任务专属编码/模态门控 + 跨任务注意力
# =============================================================================
class CrossTaskAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim ** -0.5
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)

    def forward(self, query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor):
        scores = self.to_q(query) @ self.to_k(keys).transpose(-1, -2) * self.scale
        attention = scores.softmax(dim=-1)
        return attention @ self.to_v(values), attention

class CSPNet(nn.Module):
    """CSPNet 主模型：三任务独立编码、任务专属模态门控和跨任务注意力。"""

    def __init__(self, s2_dim: int, gf3_dim: int, s2_hidden: int = 32,
                 gf3_hidden: int = 32, num_tasks: int = 3,
                 fusion: str = PROPOSED, cross_task: bool = True,
                 head_width: int = 32, dropout: float = DROPOUT):
        super().__init__()

        self.num_tasks = num_tasks
        self.fusion = PROPOSED
        self.cross_task = True
        self.s2_hidden = s2_hidden
        self.gf3_hidden = gf3_hidden
        self.feature_dim = dim = s2_hidden + gf3_hidden
        self.dropout = dropout

        self.task_s2_encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(s2_dim, 32), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(32, s2_hidden), nn.ReLU()) for _ in range(num_tasks)
        ])
        self.task_gf3_encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(gf3_dim, 32), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(32, gf3_hidden), nn.ReLU()) for _ in range(num_tasks)
        ])

        self.cross_attn = CrossTaskAttention(dim)
        head_input = 2 * dim
        self.task_heads = nn.ModuleList([
            NIGRegressionHead(head_input) for _ in range(num_tasks)
        ])

        # 保持主模型原有的权重初始化顺序。
        self.apply(self._init_weights)
        self.task_gates = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid()) for _ in range(num_tasks)
        ])
        self.task_gates.apply(self._init_weights)

    @staticmethod
    def _init_weights(layer):
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def encode_task(self, index: int, x_s2: torch.Tensor, x_gf3: torch.Tensor):
        return self.task_s2_encoders[index](x_s2), self.task_gf3_encoders[index](x_gf3)

    def modality_gate(self, index: int, optical: torch.Tensor, sar: torch.Tensor):
        combined = torch.cat((optical, sar), dim=1)
        return self.task_gates[index](combined)

    def fuse_modalities(self, index: int, optical: torch.Tensor, sar: torch.Tensor):
        combined = torch.cat((optical, sar), dim=1)
        return combined * self.task_gates[index](combined)

    def forward(self, x_s2: torch.Tensor, x_gf3: torch.Tensor):
        features = []
        for i in range(self.num_tasks):
            optical, sar = self.encode_task(i, x_s2, x_gf3)
            features.append(self.fuse_modalities(i, optical, sar))

        outputs = []
        for i, private in enumerate(features):
            other = torch.stack(features[:i] + features[i + 1:], dim=1)
            cross, _ = self.cross_attn(private.unsqueeze(1), other, other)
            cross = cross.squeeze(1)
            outputs.append(self.task_heads[i](torch.cat((private, cross), dim=1)))
        return outputs

def predict_matrix(model, x_s2, x_gf3):
    """返回拼接的 gamma 矩阵（保持下游 OOF 兼容），同时可额外获取不确定性。"""
    outputs = model(x_s2, x_gf3)
    gammas = [out[0].unsqueeze(1) for out in outputs]
    return torch.cat(gammas, dim=1)

def predict_matrix_with_uncertainty(model, x_s2, x_gf3):
    """额外返回每任务总不确定性（用于 AGB 融合和校准图）。"""
    outputs = model(x_s2, x_gf3)
    gammas = [out[0].unsqueeze(1) for out in outputs]
    uncertainties = []
    for out in outputs:
        u_total, _, _ = decompose_uncertainty(out[1], out[2], out[3])
        uncertainties.append(u_total.unsqueeze(1))
    return torch.cat(gammas, dim=1), torch.cat(uncertainties, dim=1)

# ↓↓↓ 在这里插入 predict_nig_full ↓↓↓
def predict_nig_full(model, x_s2, x_gf3, y_sd=None, y_mean=None):
    """
    返回 NIG 完整不确定性分解（原始尺度）
    """
    outputs = model(x_s2, x_gf3)
    results = []
    for i, out in enumerate(outputs):
        gamma, v, alpha, beta = out
        u_total, u_alea, u_epi = decompose_uncertainty(v, alpha, beta)

        gamma_d = gamma.detach().cpu() if isinstance(gamma, torch.Tensor) else torch.tensor(gamma)
        u_total_d = u_total.detach().cpu() if isinstance(u_total, torch.Tensor) else torch.tensor(u_total)
        u_alea_d = u_alea.detach().cpu() if isinstance(u_alea, torch.Tensor) else torch.tensor(u_alea)
        u_epi_d = u_epi.detach().cpu() if isinstance(u_epi, torch.Tensor) else torch.tensor(u_epi)
        v_d = v.detach().cpu() if isinstance(v, torch.Tensor) else torch.tensor(v)
        alpha_d = alpha.detach().cpu() if isinstance(alpha, torch.Tensor) else torch.tensor(alpha)
        beta_d = beta.detach().cpu() if isinstance(beta, torch.Tensor) else torch.tensor(beta)

        if y_sd is not None and y_mean is not None:
            sd = y_sd[i] if hasattr(y_sd, '__len__') else y_sd
            mean = y_mean[i] if hasattr(y_mean, '__len__') else y_mean
            gamma_d = gamma_d * sd + mean
            u_total_d = u_total_d * (sd ** 2)
            u_alea_d = u_alea_d * (sd ** 2)
            u_epi_d = u_epi_d * (sd ** 2)

        sigma = torch.sqrt(u_total_d + 1e-8)
        pred_scale = torch.sqrt((beta_d * (1.0 + v_d)) / (v_d * alpha_d) + 1e-8)
        if y_sd is not None:
            sd_value = y_sd[i] if hasattr(y_sd, '__len__') else y_sd
            pred_scale = pred_scale * float(sd_value)
        df = 2.0 * alpha_d
        q_each = torch.as_tensor(stats.t.ppf(0.975, df=df.numpy()), dtype=torch.float32)
        lower_95 = gamma_d - q_each * pred_scale
        upper_95 = gamma_d + q_each * pred_scale
        results.append({
            'gamma': gamma_d, 'v': v_d, 'alpha': alpha_d, 'beta': beta_d,
            'u_total': u_total_d, 'u_alea': u_alea_d, 'u_epi': u_epi_d,
            'sigma': sigma, 'pred_scale': pred_scale, 'df': df,
            'lower_95': lower_95, 'upper_95': upper_95,
        })
    return results

# =============================================================================
# 3. 数据读取和指标
# =============================================================================
def load_data(path: Path):
    content = path.read_bytes()
    frame = pd.read_excel(path)
    source_frame = pd.read_excel(path, dtype=object, keep_default_na=False)
    frame.columns = frame.columns.astype(str).str.strip()
    required = [*S2_COLUMNS, *GF3_COLUMNS, *TASK_COLUMNS.values(), "日期", "样点", "作物类型"]
    missing = [column for column in required if column not in frame.columns]
    crops = frame["作物类型"].astype("string").str.normalize("NFKC").str.strip().map({
        "玉米": "Corn", "大豆": "Soybean", "Corn": "Corn", "Soybean": "Soybean"
    })
    s2 = frame[S2_COLUMNS].to_numpy(dtype=np.float32)
    gf3 = frame[GF3_COLUMNS].to_numpy(dtype=np.float32)
    observed = frame[list(TASK_COLUMNS.values())].to_numpy(dtype=np.float32)
    fvc = observed[:, list(TASK_COLUMNS).index("FVC")]
    data_hash = hashlib.sha256(content).hexdigest()
    return frame, source_frame, s2, gf3, observed, crops.to_numpy(dtype=str), data_hash

def get_months(frame: pd.DataFrame) -> np.ndarray:
    dates = frame["日期"]
    if pd.api.types.is_datetime64_any_dtype(dates):
        months = dates.dt.month
    elif pd.api.types.is_numeric_dtype(dates):
        months = pd.to_numeric(dates, errors="coerce")
    else:
        dt = pd.to_datetime(dates, errors="coerce")
        if dt.notna().all():
            months = dt.dt.month
        else:
            months = pd.to_numeric(dates, errors="coerce")
    return months.astype(int).to_numpy()

def task_metrics(observed, predicted, task_name=None):
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    single_task = observed.ndim == 1
    if single_task:
        observed = observed.reshape(-1, 1)
        predicted = predicted.reshape(-1, 1)
    err = predicted - observed
    mse = np.mean(err ** 2, axis=0)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(err), axis=0)
    variance = observed.var(axis=0)
    mean_abs = np.abs(observed.mean(axis=0))
    r2 = 1.0 - np.divide(mse, variance, out=np.full_like(mse, np.nan), where=variance > 0)
    rrmse = np.divide(100.0 * rmse, mean_abs, out=np.full_like(rmse, np.nan), where=mean_abs > 0)
    rpd = np.divide(np.sqrt(variance), rmse, out=np.full_like(rmse, np.nan), where=rmse > 0)
    covariance = ((observed - observed.mean(axis=0)) * (predicted - predicted.mean(axis=0))).mean(axis=0)
    corr_scale = np.sqrt(variance * predicted.var(axis=0))
    corr = np.divide(covariance, corr_scale, out=np.full_like(rmse, np.nan), where=corr_scale > 0)
    rows = []
    task_labels = [task_name or TASK_NAMES[0]] if single_task else TASK_NAMES
    for i, task in enumerate(task_labels):
        rows.append({"task": task, "r2": r2[i], "rmse": rmse[i], "mae": mae[i],
                     "rrmse": rrmse[i], "rpd": rpd[i], "correlation": corr[i], "mse": mse[i]})
    return rows

# =============================================================================
# 4. 数据标准化、训练和嵌套五折
# =============================================================================
def prepare_split(s2, gf3, observed, train_idx, val_idx=None):
    scaler_s2 = StandardScaler().fit(s2[train_idx])
    scaler_gf3 = StandardScaler().fit(gf3[train_idx])
    y_train = observed[train_idx]
    y_mean = y_train.mean(axis=0)
    y_sd = y_train.std(axis=0)

    train = (
        torch.as_tensor(scaler_s2.transform(s2[train_idx]), dtype=torch.float32),
        torch.as_tensor(scaler_gf3.transform(gf3[train_idx]), dtype=torch.float32),
        torch.as_tensor((y_train - y_mean) / y_sd, dtype=torch.float32),
    )
    val = None
    if val_idx is not None:
        val = (
            torch.as_tensor(scaler_s2.transform(s2[val_idx]), dtype=torch.float32),
            torch.as_tensor(scaler_gf3.transform(gf3[val_idx]), dtype=torch.float32),
            torch.as_tensor((observed[val_idx] - y_mean) / y_sd, dtype=torch.float32),
            observed[val_idx].copy(),
        )
    preprocessing = {
        "s2_features": S2_COLUMNS, "s2_mean": scaler_s2.mean_.tolist(), "s2_scale": scaler_s2.scale_.tolist(),
        "gf3_features": GF3_COLUMNS, "gf3_mean": scaler_gf3.mean_.tolist(), "gf3_scale": scaler_gf3.scale_.tolist(),
        "target_columns": list(TASK_COLUMNS.values()), "target_mean": y_mean.tolist(), "target_scale": y_sd.tolist(),
    }
    return {"train": train, "val": val, "mean": y_mean, "sd": y_sd, "preprocessing": preprocessing}

def make_model_config(s2_width, gf3_width, fusion=PROPOSED, cross_task=True, head_width=32):
    return dict(s2_dim=len(S2_COLUMNS), gf3_dim=len(GF3_COLUMNS), s2_hidden=int(s2_width),
                gf3_hidden=int(gf3_width), num_tasks=len(TASK_NAMES), fusion=fusion,
                cross_task=bool(cross_task), head_width=int(head_width), dropout=DROPOUT)

def fit_model(prepared, *, config, batch_size, lr, seed, epoch_limit, early_stop):
    """统一训练函数；early_stop=True 时按联合验证 MSE 选共同权重。"""
    set_seed(seed)
    train = prepared["train"]
    val = prepared["val"]
    loader = DataLoader(TensorDataset(*train), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CSPNet(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    train_s2, train_gf3, train_y = (x.to(device) for x in train)
    val_tensors = None
    if val is not None:
        val_tensors = tuple(x.to(device) if torch.is_tensor(x) else x for x in val[:3])
        val_true = val[3]
    history = []
    best_loss = float("inf")
    best_state = None
    best_epoch = None
    best_predictions = None
    reference_loss = float("inf")
    reference_epoch = None
    trigger_epoch = None

    for epoch in range(1, epoch_limit + 1):
        model.train()
        for xb_s2, xb_gf3, yb in loader:
            xb_s2, xb_gf3, yb = xb_s2.to(device), xb_gf3.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(xb_s2, xb_gf3)
            loss = 0.0
            for task_idx, out in enumerate(outputs):
                gamma, v, alpha, beta = out
                task_loss = total_nig_loss(yb[:, task_idx], gamma, v, alpha, beta, lambda_reg=0.05)
                loss = loss + task_loss
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_pred = predict_matrix(model, train_s2, train_gf3)
            train_task_mse = (train_pred - train_y).square().mean(dim=0)
            train_joint = train_task_mse.sum().item()
            row = {"epoch": epoch, "train_loss": float(train_joint)}
            for task, value in zip(TASK_NAMES, train_task_mse.cpu().numpy()):
                row[f"train_mse_{task}"] = float(value)
            if val_tensors is not None:
                val_pred_scaled = predict_matrix(model, val_tensors[0], val_tensors[1])
                val_task_mse = (val_pred_scaled - val_tensors[2]).square().mean(dim=0)
                val_joint = val_task_mse.sum().item()
                val_pred_raw = val_pred_scaled.cpu().numpy() * prepared["sd"] + prepared["mean"]
                row["val_loss"] = float(val_joint)
                for task, value in zip(TASK_NAMES, val_task_mse.cpu().numpy()):
                    row[f"val_mse_{task}"] = float(value)
                for metric in task_metrics(val_true, val_pred_raw):
                    for field in ("r2", "rmse", "mae", "rrmse", "rpd", "correlation"):
                        row[f"val_{metric['task']}_{field}"] = float(metric[field])
            history.append(row)

        if early_stop:
            if val_joint < best_loss:
                best_loss = val_joint
                best_epoch = epoch
                best_predictions = val_pred_raw.copy()
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if val_joint < reference_loss - MIN_DELTA:
                reference_loss = val_joint
                reference_epoch = epoch
            if reference_epoch is None:
                reference_epoch = epoch
            if epoch - reference_epoch >= PATIENCE:
                trigger_epoch = epoch
                break

    if early_stop:
        model.load_state_dict(best_state)
        result = {
            "best_val_joint_mse": float(best_loss), "best_epoch": int(best_epoch),
            "reference_epoch": int(reference_epoch) if reference_epoch is not None else None,
            "trigger_epoch": int(trigger_epoch) if trigger_epoch is not None else np.nan,
            "last_epoch": int(history[-1]["epoch"]),
            "stop_reason": "patience" if trigger_epoch is not None else "max_epoch",
            "n_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        }
        for metric in task_metrics(val_true, best_predictions):
            task = metric["task"]
            result[f"best_val_{task}_rmse"] = float(metric["rmse"])
            result[f"best_val_{task}_r2"] = float(metric["r2"])
        return model, result, history, best_predictions
    else:
        result = {
            "best_epoch": int(epoch_limit), "trigger_epoch": np.nan,
            "last_epoch": int(history[-1]["epoch"]), "best_val_joint_mse": np.nan,
            "n_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        }
        return model, result, history, None

def build_nested_specs(n_samples, sites=None):
    outer_cv = KFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    fold_specs = []
    outer_rows, inner_rows, outer_counts, inner_counts = [], [], [], []
    for outer_fold, (development_idx, test_idx) in enumerate(outer_cv.split(np.arange(n_samples)), start=1):
        inner_cv = KFold(n_splits=5, shuffle=True, random_state=INNER_SEED + outer_fold)
        inner_splits = []
        for inner_fold, (train_pos, val_pos) in enumerate(inner_cv.split(development_idx), start=1):
            train_idx = development_idx[train_pos]
            val_idx = development_idx[val_pos]
            seed = TRAIN_SEED + (outer_fold - 1) * 5 + inner_fold - 1
            inner_splits.append({"inner_fold": inner_fold, "train_idx": train_idx,
                                 "val_idx": val_idx, "training_seed": seed})
            inner_counts.append({"outer_fold": outer_fold, "inner_fold": inner_fold,
                                 "n_train": len(train_idx), "n_val": len(val_idx), "training_seed": seed})
            for role, rows in (("inner_train", train_idx), ("inner_validation", val_idx)):
                inner_rows.extend({"outer_fold": outer_fold, "inner_fold": inner_fold,
                                   "Excel_row": int(i) + 2, "role": role} for i in np.sort(rows))
        fold_specs.append({"fold": outer_fold, "development_idx": development_idx,
                           "test_idx": test_idx, "inner_splits": inner_splits,
                           "inner_seed": INNER_SEED + outer_fold,
                           "refit_seed": TRAIN_SEED + 25 + outer_fold - 1})
        overlap = 0
        if sites is not None:
            dev_sites = set(pd.Series(np.asarray(sites)[development_idx]).dropna())
            test_sites = set(pd.Series(np.asarray(sites)[test_idx]).dropna())
            overlap = len(dev_sites & test_sites)
        outer_counts.append({"fold": outer_fold, "n_development": len(development_idx),
                             "n_test": len(test_idx), "inner_split_seed": INNER_SEED + outer_fold,
                             "refit_seed": TRAIN_SEED + 25 + outer_fold - 1,
                             "n_site_id_overlap_test_vs_development": overlap})
        for role, rows in (("outer_development", development_idx), ("outer_test", test_idx)):
            outer_rows.extend({"outer_fold": outer_fold, "Excel_row": int(i) + 2,
                               "role": role, "site": (np.asarray(sites)[i] if sites is not None else np.nan)}
                              for i in rows)
    return (fold_specs, pd.DataFrame(outer_rows), pd.DataFrame(inner_rows),
            pd.DataFrame(outer_counts), pd.DataFrame(inner_counts))

def candidate_grid():
    configs = list(product(BATCH_SIZES, S2_DIMS, GF3_DIMS, S2_FIRST_WIDTHS,
                           GF3_FIRST_WIDTHS, HEAD_WIDTHS, LEARNING_RATES))
    return configs

def tune_main_model(spec, s2, gf3, observed):
    """在一个外层开发集内完成 48 组候选 × 5 个内层折的联合选参。"""
    fold_id = spec["fold"]
    prepared = []
    for split in spec["inner_splits"]:
        prep = prepare_split(s2, gf3, observed, split["train_idx"], split["val_idx"])
        prepared.append((split, prep))

    grid = candidate_grid()
    candidate_rows, ranking_rows = [], []
    best_key = (np.inf, np.inf, np.inf)
    winner = None
    winner_config = None
    winner_inner_rows = None
    winner_histories = None
    for candidate_id, config_tuple in enumerate(grid, start=1):
        batch, s2_width, gf3_width, s2_first, gf3_first, head_width, lr = config_tuple
        model_config = make_model_config(s2_width, gf3_width, PROPOSED, True, head_width)
        inner_result_rows, inner_histories = [], []
        for split, prep in prepared:
            inner_fold = split["inner_fold"]
            _, result, history, _ = fit_model(
                prep, config=model_config, batch_size=batch, lr=lr,
                seed=split["training_seed"], epoch_limit=MAX_EPOCH, early_stop=True)
            row = {"outer_fold": fold_id, "candidate": candidate_id,
                   "batch": batch, "s2_hidden": s2_width, "gf3_hidden": gf3_width,
                   "s2_first_width": s2_first, "gf3_first_width": gf3_first,
                   "head_width": head_width, "lr": lr,
                   "inner_fold": inner_fold, "training_seed": split["training_seed"], **result}
            inner_result_rows.append(row)
            inner_histories.append(pd.DataFrame(history).assign(
                outer_fold=fold_id, candidate=candidate_id, inner_fold=inner_fold,
                batch=batch, s2_hidden=s2_width, gf3_hidden=gf3_width, head_width=head_width, lr=lr))

        candidate_rows.extend(inner_result_rows)
        losses = np.asarray([r["best_val_joint_mse"] for r in inner_result_rows], dtype=float)
        epochs = np.asarray([r["best_epoch"] for r in inner_result_rows], dtype=int)
        loss_mean = float(losses.mean())
        loss_sd = float(losses.std(ddof=1))
        epoch_sd = float(epochs.std(ddof=1))
        summary = {
            "outer_fold": fold_id, "candidate": candidate_id,
            "batch": batch, "s2_width": s2_width, "gf3_width": gf3_width,
            "s2_first_width": s2_first, "gf3_first_width": gf3_first,
            "head_width": head_width, "lr": lr,
            "mean_joint_validation_MSE": loss_mean,
            "sd_joint_validation_MSE": loss_sd,
            "epoch_min": int(epochs.min()), "epoch_median": int(np.median(epochs)),
            "epoch_max": int(epochs.max()), "epoch_std": epoch_sd,
            "best_epochs": ", ".join(map(str, epochs.tolist())),
            "triggered_inner_folds": int(sum(pd.notna(r["trigger_epoch"]) for r in inner_result_rows)),
        }
        for task in TASK_NAMES:
            summary[f"mean_RMSE_{task}"] = float(np.mean([r[f"best_val_{task}_rmse"] for r in inner_result_rows]))
            summary[f"mean_R2_{task}"] = float(np.mean([r[f"best_val_{task}_r2"] for r in inner_result_rows]))
        ranking_rows.append(summary)
        key = (loss_mean, epoch_sd, candidate_id)
        if key < best_key:
            best_key = key
            winner = summary
            winner_config = (batch, s2_width, gf3_width, s2_first, gf3_first, head_width, lr)
            winner_inner_rows = inner_result_rows
            winner_histories = inner_histories

    return (winner, winner_config, pd.DataFrame(ranking_rows),
            pd.DataFrame(candidate_rows), pd.DataFrame(winner_inner_rows),
            pd.concat(winner_histories, ignore_index=True))

def refit_outer_model(spec, s2, gf3, observed, config_tuple, fusion, cross_task,
                      epochs, seed, model_label, batch_override=None):
    batch, s2_width, gf3_width, s2_first, gf3_first, head_width, lr = config_tuple
    if batch_override is not None:
        batch = batch_override
    prepared = prepare_split(s2, gf3, observed, spec["development_idx"])
    model_config = make_model_config(s2_width, gf3_width, fusion, cross_task, head_width)
    model, result, history, _ = fit_model(
        prepared, config=model_config, batch_size=batch, lr=lr, seed=seed,
        epoch_limit=int(epochs), early_stop=False)
    device = next(model.parameters()).device
    test_idx = spec["test_idx"]
    scaler_s2 = StandardScaler().fit(s2[spec["development_idx"]])
    scaler_gf3 = StandardScaler().fit(gf3[spec["development_idx"]])
    x_s2 = torch.as_tensor(scaler_s2.transform(s2[test_idx]), dtype=torch.float32, device=device)
    x_gf3 = torch.as_tensor(scaler_gf3.transform(gf3[test_idx]), dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        pred_scaled = predict_matrix(model, x_s2, x_gf3).cpu().numpy()
        nig_results = predict_nig_full(
            model, x_s2, x_gf3,
            y_sd=np.asarray(prepared["sd"]),
            y_mean=np.asarray(prepared["mean"])
        )
        uncertainty_dict = {
            'gamma': torch.stack([r['gamma'] for r in nig_results]).T.numpy(),
            'u_total': torch.stack([r['u_total'] for r in nig_results]).T.numpy(),
            'u_alea': torch.stack([r['u_alea'] for r in nig_results]).T.numpy(),
            'u_epi': torch.stack([r['u_epi'] for r in nig_results]).T.numpy(),
            'sigma': torch.stack([r['sigma'] for r in nig_results]).T.numpy(),
            'pred_scale': torch.stack([r['pred_scale'] for r in nig_results]).T.numpy(),
            'df': torch.stack([r['df'] for r in nig_results]).T.numpy(),
            'lower_95': torch.stack([r['lower_95'] for r in nig_results]).T.numpy(),
            'upper_95': torch.stack([r['upper_95'] for r in nig_results]).T.numpy(),
        }
    pred_raw = pred_scaled * prepared["sd"] + prepared["mean"]
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    checkpoint = {
        "model": model_label, "model_type": "CSPNet", "model_config": model_config,
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "tasks": TASK_NAMES, "target_columns": list(TASK_COLUMNS.values()),
        "fold": spec["fold"], "batch_size": int(batch), "lr": float(lr),
        "optimizer": "AdamW", "weight_decay": WEIGHT_DECAY, "dropout": DROPOUT,
        "criterion": "sum of three task-wise NIG negative log-likelihoods with evidence regularization",
        "best_epoch_refit": int(epochs), "training_seed": int(seed),
        "split_seed": SPLIT_SEED, "inner_seed": spec["inner_seed"],
        "preprocessing": prepared["preprocessing"],
        "train_excel_rows": (spec["development_idx"] + 2).tolist(),
        "test_excel_rows": (test_idx + 2).tolist(),
        "trainable_parameters": n_params,
    }
    return model, pred_raw, pd.DataFrame(history).assign(fold=spec["fold"],
                                                         model=model_label), checkpoint, uncertainty_dict


def main():
    set_seed(SPLIT_SEED)
    _, _, s2, gf3, observed, _, _ = load_data(INPUT_FILE)
    fold_specs, _, _, _, _ = build_nested_specs(len(observed), None)
    main_oof = np.full_like(observed, np.nan, dtype=float)
    for spec in fold_specs:
        _, config_tuple, _, _, winner_inner, _ = tune_main_model(spec, s2, gf3, observed)
        median_epochs = int(np.median(winner_inner.best_epoch.to_numpy(dtype=int)))
        _, pred, _, _, _ = refit_outer_model(
            spec, s2, gf3, observed, config_tuple, PROPOSED, True, median_epochs,
            spec["refit_seed"], PROPOSED)
        main_oof[spec["test_idx"]] = pred
    return main_oof


if __name__ == "__main__":
    main()
