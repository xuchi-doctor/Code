# -*- coding: utf-8 -*-
"""AGBNet """

import os
import random
import warnings
from io import BytesIO
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')


# ==================== 随机种子 ====================
def set_all_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


SEED = 42
INNER_SEED = 1042
RUN_SEED = 42
set_all_seeds(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================== 基本参数 ====================
task_names = ['AGB']
task = task_names[0]
target_column, unit = {'PH': ('Height', 'm'), 'AGB': ('生物量', 'kg/m²'),
                       'LAI': ('LAI', ''), 'FVC': ('FVC', '')}[task]
unit_suffix = f" ({unit})" if unit else ""

# ==================== 超参数搜索范围 ====================
batch_sizes = [32]
s2_dims = [16,32]
gf3_dims = [8,16]
growth_dims = [8,16]
SHEET_NAME = '不确定性预测'
CANOPY_SELECTION = 'LAI_FVC_PH'
USE_CROP_MONTH_CONTEXT = True
CANOPY_COLUMN_MAP = {
    'LAI': ('LAI_predicted', 'LAI_U_total'),
    'FVC': ('FVC_predicted', 'FVC_U_total'),
    'PH':  ('PH_predicted', 'PH_U_total'),
}
S2_COLUMNS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']
S1_COLUMNS = ['Sigma0_VV_', 'Sigma0_VH_', 'RSTI', 'NDSTI']
s2_first_widths = [32]
gf3_first_widths = [32]
growth_first_widths = [32]
head_widths = [64]
sensitivity_rates = [1e-3, 2e-3, 3e-3]
learning_rates = sensitivity_rates.copy()
max_epoch = 500
PATIENCE = 50
MIN_DELTA = 1e-5

# 快速冒烟：设 AGBNET_FAST_TEST=1 缩小训练规模。
if os.environ.get('AGBNET_FAST_TEST', '0') == '1':
    learning_rates = [1e-3]
    max_epoch = min(max_epoch, 3)
    PATIENCE = min(PATIENCE, 1)

# ==================== 读取数据 ====================
file_path = (os.environ.get('AGBNET_INPUT_FILE')
             or r"C:\Users\Administrator\Desktop\WDP\2021-2022you.xlsx")
df = pd.read_excel(file_path, sheet_name=SHEET_NAME)

ROW_START, ROW_END = 0, None
df = df.iloc[slice(ROW_START, ROW_END)].reset_index(drop=True)

selected_canopy = CANOPY_SELECTION.split('_')
months = pd.to_numeric(df['日期'], errors='raise').to_numpy(dtype=int)
X_s2 = df[S2_COLUMNS].to_numpy(dtype=np.float32)
s2_feature_names = S2_COLUMNS.copy()
X_gf3 = df[S1_COLUMNS].to_numpy(dtype=np.float32)
gf3_feature_names = S1_COLUMNS.copy()

canopy_cols = [CANOPY_COLUMN_MAP[k][0] for k in selected_canopy]
uncertainty_cols = [CANOPY_COLUMN_MAP[k][1] for k in selected_canopy]
X_canopy = df[canopy_cols].to_numpy(dtype=np.float32)
X_uncertainty = df[uncertainty_cols].to_numpy(dtype=np.float32)
X_uncertainty = np.clip(X_uncertainty, 0.0, None)

crop_types = df['作物类型'].astype('string').str.normalize('NFKC').str.strip()
crop_types_english = crop_types.map({'大豆': 'Soybean', '玉米': 'Corn'}).to_numpy(dtype=str)
context_parts, context_names = [], []
if USE_CROP_MONTH_CONTEXT:
    crop_onehot = np.column_stack([(crop_types_english == 'Soybean').astype(np.float32),
                                   (crop_types_english == 'Corn').astype(np.float32)])
    month_onehot = np.column_stack([(months == m).astype(np.float32) for m in (6, 7, 8)])
    context_parts.extend([crop_onehot, month_onehot])
    context_names.extend(['Context_Crop_Soybean', 'Context_Crop_Corn',
                          'Context_Month_6', 'Context_Month_7', 'Context_Month_8'])
X_context = (np.concatenate(context_parts, axis=1).astype(np.float32)
             if context_parts else np.empty((len(df), 0), dtype=np.float32))
# X_growth = [冠层预测值 | U_total | 作物/月上下文]
X_growth = np.concatenate([X_canopy, X_uncertainty, X_context], axis=1).astype(np.float32)
canopy_dim = X_canopy.shape[1]
growth_feature_names = canopy_cols + uncertainty_cols + context_names

y_raw = df[target_column].to_numpy(dtype=np.float32).reshape(-1, 1)


# ==================== 指标函数 ====================
def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return [1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan]


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    return [float(np.sqrt(np.mean((y_true - y_pred) ** 2)))]


def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    return [float(np.mean(np.abs(y_true - y_pred)))]


def rrmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    denom = np.mean(np.abs(y_true))
    return [100.0 * rmse(y_true, y_pred)[0] / denom if denom > 0 else np.nan]


def nrmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    span = y_true.max() - y_true.min()
    return [100.0 * rmse(y_true, y_pred)[0] / span if span > 0 else np.nan]


# ==================== AGBNet 两级门控融合模型 ====================
class AGBNet(nn.Module):
    """AGBNet：先进行冠层编码特征门控，再执行三模态融合门控。

    第一层：每个冠层参数独立编码；门控权重由全部冠层预测值、全部对应
    U_total、月份和作物类型共同决定；门控向量在编码之后逐通道缩放。
    第二层：S-2、S-1(GF-3) 与门控后的冠层特征拼接，经 Sigmoid 逐特征门控与回归头。
    """

    def __init__(self, s2_dim=10, gf3_dim=4, growth_dim=3, canopy_dim=3,
                 reliability_dim=3, s2_hidden=32, gf3_hidden=32, growth_hidden=32,
                 s2_first_width=32, gf3_first_width=32, growth_first_width=32,
                 head_width=32):
        super().__init__()
        self.s2_hidden = int(s2_hidden)
        self.gf3_hidden = int(gf3_hidden)
        self.growth_hidden = int(growth_hidden)
        self.canopy_dim = int(canopy_dim)
        self.reliability_dim = int(reliability_dim)
        # x_growth = [全部标准化冠层预测值 | 全部标准化U_total | 标准化月份/作物类型]
        self.context_dim = max(0, self.reliability_dim - self.canopy_dim)
        self.gate_condition_dim = 2 * self.canopy_dim + self.context_dim

        # 将总冠层隐藏维度分配给每个被选择的冠层参数。
        base_width, remainder = divmod(self.growth_hidden, self.canopy_dim)
        self.canopy_hidden_dims = [base_width + (1 if i < remainder else 0)
                                   for i in range(self.canopy_dim)]

        self.s2_encoder = nn.Sequential(
            nn.Linear(s2_dim, s2_first_width), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(s2_first_width, self.s2_hidden), nn.ReLU(),
        )
        self.gf3_encoder = nn.Sequential(
            nn.Linear(gf3_dim, gf3_first_width), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(gf3_first_width, self.gf3_hidden), nn.ReLU(),
        )

        # 每个冠层参数有独立编码器与通道门控。
        self.canopy_encoders = nn.ModuleList()
        self.canopy_feature_gates = nn.ModuleList()
        for hidden_dim in self.canopy_hidden_dims:
            self.canopy_encoders.append(nn.Sequential(
                nn.Linear(1, growth_first_width), nn.ReLU(), nn.Dropout(0.4),
                nn.Linear(growth_first_width, hidden_dim), nn.ReLU(),
            ))
            self.canopy_feature_gates.append(nn.Sequential(
                nn.Linear(self.gate_condition_dim, 16), nn.ReLU(),
                nn.Linear(16, hidden_dim), nn.Sigmoid(),
            ))

        combined_dim = self.s2_hidden + self.gf3_hidden + self.growth_hidden
        # 第二层：拼接后逐特征 Sigmoid 门控。
        self.agb_gate = nn.Sequential(nn.Linear(combined_dim, combined_dim), nn.Sigmoid())
        self.agb_head = nn.Sequential(
            nn.Linear(combined_dim, head_width), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(head_width, 1),
        )

    def forward(self, x_s2, x_gf3, x_growth):
        x_canopy = x_growth[:, :self.canopy_dim]
        x_uncertainty = x_growth[:, self.canopy_dim:2 * self.canopy_dim]
        x_context = x_growth[:, 2 * self.canopy_dim:]
        gate_condition = torch.cat((x_canopy, x_uncertainty, x_context), dim=1)

        # 第一层门控：逐冠层参数编码并通道缩放。
        canopy_features = []
        for j in range(self.canopy_dim):
            encoded = self.canopy_encoders[j](x_canopy[:, j:j + 1])
            gate_vector = self.canopy_feature_gates[j](gate_condition)
            canopy_features.append(encoded * gate_vector)
        f_growth = torch.cat(canopy_features, dim=1)

        f_s2 = self.s2_encoder(x_s2)
        f_gf3 = self.gf3_encoder(x_gf3)

        # 第二层门控：三模态自适应融合。
        combined = torch.cat((f_s2, f_gf3, f_growth), dim=1)
        gate = self.agb_gate(combined)
        fused = combined * gate
        return self.agb_head(fused)


# ==================== 候选配置与嵌套五折划分 ====================
combos = list(product(batch_sizes, s2_dims, gf3_dims, growth_dims,
                      s2_first_widths, gf3_first_widths, growth_first_widths,
                      head_widths, learning_rates))

outer_cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
fold_specs = []
for fold, (development_idx, test_idx) in enumerate(outer_cv.split(X_s2), start=1):
    inner_split_seed = INNER_SEED + fold
    refit_seed = RUN_SEED + 25 + fold - 1
    inner_cv = KFold(n_splits=5, shuffle=True, random_state=inner_split_seed)
    inner_splits = []
    for inner_fold, (train_pos, val_pos) in enumerate(inner_cv.split(development_idx), start=1):
        train_idx, val_idx = development_idx[train_pos], development_idx[val_pos]
        training_seed = RUN_SEED + (fold - 1) * 5 + inner_fold - 1
        inner_splits.append(dict(inner_fold=inner_fold, train_idx=train_idx,
                                 val_idx=val_idx, training_seed=training_seed))
    fold_specs.append(dict(fold=fold, development_idx=development_idx, test_idx=test_idx,
                           inner_split_seed=inner_split_seed, refit_seed=refit_seed,
                           inner_splits=inner_splits))


# ==================== 数据标准化 ====================
def prepare_agbnet_split(train_idx, val_idx=None):
    """仅用传入的训练行拟合各模态与目标的标准化参数。"""
    scaler_s2 = StandardScaler().fit(X_s2[train_idx])
    scaler_gf3 = StandardScaler().fit(X_gf3[train_idx])
    scaler_growth = StandardScaler().fit(X_growth[train_idx])
    y_train = y_raw[train_idx]
    y_mean, y_std = y_train.mean(axis=0), y_train.std(axis=0)

    train = (
        torch.as_tensor(scaler_s2.transform(X_s2[train_idx]), dtype=torch.float32),
        torch.as_tensor(scaler_gf3.transform(X_gf3[train_idx]), dtype=torch.float32),
        torch.as_tensor(scaler_growth.transform(X_growth[train_idx]), dtype=torch.float32),
        torch.as_tensor((y_train - y_mean) / y_std, dtype=torch.float32),
    )
    validation = None
    if val_idx is not None:
        y_val = y_raw[val_idx]
        validation = (
            torch.as_tensor(scaler_s2.transform(X_s2[val_idx]), dtype=torch.float32, device=device),
            torch.as_tensor(scaler_gf3.transform(X_gf3[val_idx]), dtype=torch.float32, device=device),
            torch.as_tensor(scaler_growth.transform(X_growth[val_idx]), dtype=torch.float32, device=device),
            torch.as_tensor((y_val - y_mean) / y_std, dtype=torch.float32, device=device),
            y_val,
        )
    preprocessing = {
        's2_features': s2_feature_names.copy(),
        's2_mean': scaler_s2.mean_.tolist(), 's2_scale': scaler_s2.scale_.tolist(),
        's1_gf3_features': gf3_feature_names.copy(),
        'gf3_mean': scaler_gf3.mean_.tolist(), 'gf3_scale': scaler_gf3.scale_.tolist(),
        'growth_features': growth_feature_names.copy(),
        'growth_mean': scaler_growth.mean_.tolist(), 'growth_scale': scaler_growth.scale_.tolist(),
        'target_mean': y_mean.tolist(), 'target_scale': y_std.tolist(),
    }
    return train, validation, preprocessing


def fit_agbnet(prepared, config, seed, epoch_limit, *, early_stop):
    """一次训练。内层候选启用早停，固定轮次训练共用相同的训练循环。"""
    train, validation, pre = prepared
    (batch_size, s2_hidden, gf3_hidden, growth_hidden,
     s2_first_width, gf3_first_width, growth_first_width, head_width, rate) = config
    set_all_seeds(seed)
    loader = DataLoader(TensorDataset(*train), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    x_s2_train, x_gf3_train, x_growth_train, y_train = (tensor.to(device) for tensor in train)
    model = AGBNet(
        s2_dim=X_s2.shape[1], gf3_dim=X_gf3.shape[1], growth_dim=canopy_dim,
        canopy_dim=canopy_dim, reliability_dim=X_growth.shape[1] - canopy_dim,
        s2_hidden=s2_hidden, gf3_hidden=gf3_hidden, growth_hidden=growth_hidden,
        s2_first_width=s2_first_width, gf3_first_width=gf3_first_width,
        growth_first_width=growth_first_width, head_width=head_width,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-3)
    y_mean = np.asarray(pre['target_mean'], dtype=np.float32)
    y_std = np.asarray(pre['target_scale'], dtype=np.float32)

    history = []
    best_loss, reference_loss = float('inf'), float('inf')
    best_record, best_state = None, None
    reference_epoch, trigger_epoch = None, None
    for epoch in range(1, epoch_limit + 1):
        model.train()
        for xb_s2, xb_gf3, xb_growth, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb_s2.to(device), xb_gf3.to(device),
                                   xb_growth.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_loss = criterion(model(x_s2_train, x_gf3_train, x_growth_train), y_train).item()
            record = {'epoch': epoch, 'train_MSE': train_loss}
            if validation is not None:
                x_s2_val, x_gf3_val, x_growth_val, y_val_scaled, y_val = validation
                val_output = model(x_s2_val, x_gf3_val, x_growth_val)
                val_loss = criterion(val_output, y_val_scaled).item()
                val_prediction = val_output.cpu().numpy() * y_std + y_mean
                record.update(validation_MSE=val_loss,
                              validation_RMSE=float(rmse(y_val, val_prediction)[0]),
                              validation_R2=float(r2_score(y_val, val_prediction)[0]))
        history.append(record)

        if early_stop:
            if val_loss < best_loss:
                best_loss, best_record = val_loss, record
                best_state = {key: value.detach().cpu().clone()
                              for key, value in model.state_dict().items()}
            if val_loss < reference_loss - MIN_DELTA:
                reference_loss, reference_epoch = val_loss, epoch
            if epoch - reference_epoch >= PATIENCE:
                trigger_epoch = epoch
                break

    result = None
    if early_stop:
        model.load_state_dict(best_state)
        result = dict(validation_MSE=best_record['validation_MSE'],
                      validation_RMSE=best_record['validation_RMSE'],
                      validation_R2=best_record['validation_R2'],
                      best_epoch=best_record['epoch'], reference_epoch=reference_epoch,
                      trigger_epoch=trigger_epoch, last_epoch=epoch,
                      stop_reason='patience' if trigger_epoch is not None else 'max_epoch')
    return model, result, history


# ==================== 内层选参 + 外层开发集重训 ====================
selected_checkpoints = {}
for spec in fold_specs:
    fold = spec['fold']
    prepared_inner = [
        (split, prepare_agbnet_split(split['train_idx'], split['val_idx']))
        for split in spec['inner_splits']
    ]
    winning_key = (float('inf'), float('inf'), float('inf'))
    winner_config = None
    winner_epoch_max = max_epoch
    for candidate, config in enumerate(combos, start=1):
        inner_results = []
        for split, prepared in prepared_inner:
            _, result, _ = fit_agbnet(prepared, config, split['training_seed'],
                                     max_epoch, early_stop=True)
            inner_results.append(result)
        rmses = [row['validation_RMSE'] for row in inner_results]
        epochs = [row['best_epoch'] for row in inner_results]
        # 平均 RMSE 为主排序；完全并列时比较轮次离散程度，再按候选顺序。
        key = (float(np.mean(rmses)), float(np.std(epochs, ddof=1)), candidate)
        if key < winning_key:
            winning_key = key
            winner_config = config
            winner_epoch_max = max(epochs)

    (batch_size, s2_hidden, gf3_hidden, growth_hidden, s2_first_width,
     gf3_first_width, growth_first_width, head_width, rate) = winner_config
    refit_prepared = prepare_agbnet_split(spec['development_idx'])
    final_model, _, _ = fit_agbnet(refit_prepared, winner_config, spec['refit_seed'],
                                  winner_epoch_max, early_stop=False)
    selected_checkpoints[fold] = {
        'model_config': dict(
            s2_dim=X_s2.shape[1], gf3_dim=X_gf3.shape[1], growth_dim=canopy_dim,
            canopy_dim=canopy_dim, reliability_dim=X_growth.shape[1] - canopy_dim,
            s2_hidden=s2_hidden, gf3_hidden=gf3_hidden, growth_hidden=growth_hidden,
            s2_first_width=s2_first_width, gf3_first_width=gf3_first_width,
            growth_first_width=growth_first_width, head_width=head_width),
        'state_dict': {key: value.detach().cpu().clone()
                       for key, value in final_model.state_dict().items()},
        'preprocessing': refit_prepared[2],
    }

# ==================== 外层折外测试 ====================
outer_predictions = np.full(len(df), np.nan, dtype=np.float64)
outer_records = []
for spec in fold_specs:
    fold, test_idx = spec['fold'], spec['test_idx']
    checkpoint = selected_checkpoints[fold]
    model = AGBNet(**checkpoint['model_config']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    pre = checkpoint['preprocessing']
    x_s2 = X_s2[test_idx].copy()
    x_s2 -= pre['s2_mean']
    x_s2 /= pre['s2_scale']
    x_gf3 = X_gf3[test_idx].copy()
    x_gf3 -= pre['gf3_mean']
    x_gf3 /= pre['gf3_scale']
    x_growth = X_growth[test_idx].copy()
    x_growth -= pre['growth_mean']
    x_growth /= pre['growth_scale']
    with torch.no_grad():
        standardized_pred = model(
            torch.as_tensor(x_s2, device=device),
            torch.as_tensor(x_gf3, device=device),
            torch.as_tensor(x_growth, device=device),
        ).cpu().numpy()
    prediction = standardized_pred * np.asarray(pre['target_scale'], dtype=np.float32)
    prediction += np.asarray(pre['target_mean'], dtype=np.float32)
    target = y_raw[test_idx]
    outer_predictions[test_idx] = prediction.ravel()
    outer_records.append(dict(
        fold=fold, n_test=len(test_idx),
        R2=float(r2_score(target, prediction)[0]), RMSE=float(rmse(target, prediction)[0]),
        MAE=float(mae(target, prediction)[0]), rRMSE_percent=float(rrmse(target, prediction)[0]),
        nRMSE_percent=float(nrmse(target, prediction)[0])))

fold_test_scores = pd.DataFrame(outer_records)
pred_column = outer_predictions.reshape(-1, 1)
metrics = dict(R2=float(r2_score(y_raw, pred_column)[0]), RMSE=float(rmse(y_raw, pred_column)[0]),
               MAE=float(mae(y_raw, pred_column)[0]), rRMSE=float(rrmse(y_raw, pred_column)[0]),
               nRMSE=float(nrmse(y_raw, pred_column)[0]))
