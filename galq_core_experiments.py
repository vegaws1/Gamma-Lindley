
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
final_galq_experiments.py

Final consolidated experiment script for the corrected Gamma--Lindley q-model.

This script generates ALL core outputs needed for the Experiments section:

A) Theory validation
   1) q-gamma Jackson integral validation
   2) normalization / moment validation
   3) representative density shapes
   4) sampling validation on the Jackson grid
   5) classical limit q -> 1^-

B) Synthetic conditional-density experiments
   6) baseline predictive neural model (NLL-focused)
   7) identifiable neural model (parameter-recovery focused)
   8) all tables, JSON summaries, CSV prediction files, and figures

Outputs are saved under:
    experiments_outputs_final/

Notes
-----
* The synthetic identifiable experiment is intended ONLY for synthetic data,
  where the true latent parameter curves are known.
* The baseline predictive model is the one to emphasize for predictive density
  performance; the identifiable model is the one to emphasize for latent-curve
  recovery.
"""

import os
import json
import math
import random
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ============================================================
# Global configuration
# ============================================================
SEED = 1234
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")  # switch to cuda if desired and available

# Output dir resolved relative to this file (repo root), so outputs land in the
# same place regardless of the current working directory.
OUT_DIR = Path(__file__).resolve().parent.parent / "experiments_outputs_final"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["font.size"] = 11

# q / numerical stability settings
Q_EPS = 1e-3
RHO_MIN = 3.5
MAX_K_PRODUCT_NUMPY = 4000
MAX_K_PRODUCT_TORCH = 240
MAX_K_JACKSON = 4000

# ============================================================
# Utilities
# ============================================================
def set_seed(seed=SEED):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-x))


def choose_K_from_q(q, tol=1e-14, cap=MAX_K_JACKSON):
    q = float(q)
    if q <= 0.0 or q >= 1.0:
        return cap
    K = int(np.ceil(np.log(tol) / np.log(q)))
    K = max(100, K)
    return min(K, cap)


def q_number(x, q):
    return (1.0 - q ** x) / (1.0 - q)


def support_endpoint(theta, q):
    return 1.0 / ((1.0 - q) * theta)


def a_theta_beta(theta, beta):
    return beta * (1.0 + theta) - theta


# ============================================================
# q-gamma and q-exponential kernel
# ============================================================
@lru_cache(maxsize=None)
def q_gamma_cached(alpha_round, q_round, K=MAX_K_PRODUCT_NUMPY):
    """
    Gamma_q(alpha) = (1-q)^(1-alpha) * (q;q)_inf / (q^alpha; q)_inf
    computed using truncated log-products.
    """
    alpha = float(alpha_round)
    q = float(q_round)
    ks = np.arange(K, dtype=float)

    log_num = np.sum(np.log1p(-q ** (ks + 1.0)))
    log_den = np.sum(np.log1p(-(q ** (alpha + ks))))
    log_val = (1.0 - alpha) * np.log(1.0 - q) + log_num - log_den
    return float(np.exp(log_val))


def q_gamma(alpha, q, K=MAX_K_PRODUCT_NUMPY):
    return q_gamma_cached(round(float(alpha), 10), round(float(q), 10), K)


def log_E_q_kernel_numpy(y, theta, q, K=None):
    """
    Computes log E_q(-q theta y) via the product representation:
        E_q(-q theta y) = prod_{k>=1} (1 - (1-q) q^k theta y)
    valid on 0 <= y <= rho = 1 / ((1-q) theta).
    """
    if K is None:
        K = choose_K_from_q(q, tol=1e-14, cap=MAX_K_PRODUCT_NUMPY)

    rho = support_endpoint(theta, q)
    if y < 0.0 or y > rho:
        return -np.inf

    ks = np.arange(1, K + 1, dtype=float)
    terms = 1.0 - (1.0 - q) * (q ** ks) * theta * y
    terms = np.maximum(terms, 1e-300)
    return float(np.sum(np.log(terms)))


def E_q_kernel_numpy(y, theta, q, K=None):
    lv = log_E_q_kernel_numpy(y, theta, q, K=K)
    if np.isneginf(lv):
        return 0.0
    return float(np.exp(lv))


# ============================================================
# Corrected Gamma--Lindley q density and Jackson masses
# ============================================================
def corrected_galq_density(y, theta, beta, q, K=None):
    rho = support_endpoint(theta, q)
    if y < 0.0 or y > rho:
        return 0.0
    a = a_theta_beta(theta, beta)
    if a * y + 1.0 < 0.0:
        return 0.0
    return (
        (theta ** 2) / (beta * (1.0 + theta))
        * (a * y + 1.0)
        * E_q_kernel_numpy(y, theta, q, K=K)
    )


def classical_gal_density(y, theta, beta):
    if y < 0.0:
        return 0.0
    a = a_theta_beta(theta, beta)
    return (
        (theta ** 2) / (beta * (1.0 + theta))
        * (a * y + 1.0)
        * np.exp(-theta * y)
    )


def jackson_integral(func, upper, q, K=None):
    if K is None:
        K = choose_K_from_q(q, tol=1e-14, cap=MAX_K_JACKSON)
    ks = np.arange(K, dtype=float)
    xk = upper * (q ** ks)
    return float((1.0 - q) * upper * np.sum((q ** ks) * np.array([func(x) for x in xk], dtype=float)))


def jackson_grid_and_masses(theta, beta, q, K=None):
    if K is None:
        K = choose_K_from_q(q, tol=1e-14, cap=MAX_K_JACKSON)
    rho = support_endpoint(theta, q)
    ks = np.arange(K, dtype=int)
    grid = rho * (q ** ks)
    masses = np.array([
        (1.0 - q) * rho * (q ** k) * corrected_galq_density(grid[k], theta, beta, q, K=K)
        for k in ks
    ], dtype=float)
    masses = np.maximum(masses, 0.0)
    Z = masses.sum()
    if Z <= 0:
        masses = np.ones_like(masses) / len(masses)
    else:
        masses /= Z
    return grid, masses


def jackson_expectation_from_masses(g, theta, beta, q, K=None):
    grid, masses = jackson_grid_and_masses(theta, beta, q, K=K)
    vals = np.array([g(float(y)) for y in grid], dtype=float)
    return float(np.sum(masses * vals))


def sample_galq_q(theta, beta, q, n, K=None):
    grid, masses = jackson_grid_and_masses(theta, beta, q, K=K)
    idx = np.random.choice(len(grid), size=n, replace=True, p=masses)
    return grid[idx]


def quantile_from_masses(theta, beta, q, tau, K=None):
    grid, masses = jackson_grid_and_masses(theta, beta, q, K=K)
    order = np.argsort(grid)
    grid_asc = grid[order]
    masses_asc = masses[order]
    cdf_asc = np.cumsum(masses_asc)
    idx = np.searchsorted(cdf_asc, tau, side="left")
    idx = min(idx, len(grid_asc) - 1)
    return float(grid_asc[idx])


# ============================================================
# Closed-form theoretical moments
# ============================================================
def theoretical_raw_moment(r, theta, beta, q):
    """
    mu'_r = Gamma_q(r+1)/(beta(1+theta) theta^r) * (a [r+1]_q + theta)
    """
    a = a_theta_beta(theta, beta)
    return q_gamma(r + 1.0, q) / (beta * (1.0 + theta) * theta ** r) * (a * q_number(r + 1.0, q) + theta)


def theoretical_mean(theta, beta, q):
    return theoretical_raw_moment(1, theta, beta, q)


def theoretical_second_moment(theta, beta, q):
    return theoretical_raw_moment(2, theta, beta, q)


def theoretical_variance(theta, beta, q):
    m1 = theoretical_mean(theta, beta, q)
    m2 = theoretical_second_moment(theta, beta, q)
    return m2 - m1 ** 2


# ============================================================
# Theory validation experiments
# ============================================================
def validate_q_gamma_integral():
    rows = []
    q_list = [0.50, 0.70, 0.85, 0.95]
    alpha_list = [0.5, 1.0, 1.5, 2.0, 3.0]
    lambda_list = [0.7, 1.0, 1.4]

    for q in q_list:
        for alpha in alpha_list:
            for lam in lambda_list:
                upper = 1.0 / ((1.0 - q) * lam)
                K = choose_K_from_q(q)

                def f(x):
                    return (x ** (alpha - 1.0)) * E_q_kernel_numpy(x, lam, q, K=K)

                numeric = jackson_integral(f, upper, q, K=K)
                theory = q_gamma(alpha, q) / (lam ** alpha)
                abs_err = abs(numeric - theory)
                rel_err = abs_err / max(abs(theory), 1e-16)
                rows.append({
                    "q": q,
                    "alpha": alpha,
                    "lambda": lam,
                    "numeric_integral": numeric,
                    "theory": theory,
                    "abs_error": abs_err,
                    "rel_error": rel_err,
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "table_qgamma_validation.csv", index=False)

    fig = plt.figure(figsize=(7.5, 5))
    for alpha in alpha_list:
        sub = df[df["alpha"] == alpha].groupby("q", as_index=False)["rel_error"].mean()
        plt.semilogy(sub["q"], sub["rel_error"], marker="o", label=fr"$\alpha={alpha}$")
    plt.xlabel(r"$q$")
    plt.ylabel("Mean relative error")
    plt.title(r"Validation of the $q$-gamma Jackson integral representation")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_qgamma_validation_relerror.png")
    plt.close(fig)
    return df


def validate_normalization_and_moments():
    rows = []
    cases = [
        (0.7, 0.90, 0.50),
        (0.7, 1.10, 0.80),
        (1.2, 0.80, 0.60),
        (1.2, 1.20, 0.90),
        (2.0, 0.75, 0.85),
    ]

    for theta, beta, q in cases:
        K = choose_K_from_q(q)
        grid, masses = jackson_grid_and_masses(theta, beta, q, K=K)
        norm_num = masses.sum()
        norm_err = abs(norm_num - 1.0)

        mean_num = np.sum(masses * grid)
        mean_theory = theoretical_mean(theta, beta, q)
        mean_rel_error = abs(mean_num - mean_theory) / max(abs(mean_theory), 1e-16)

        m2_num = np.sum(masses * (grid ** 2))
        m2_theory = theoretical_second_moment(theta, beta, q)
        m2_rel_error = abs(m2_num - m2_theory) / max(abs(m2_theory), 1e-16)

        var_num = m2_num - mean_num ** 2
        var_theory = theoretical_variance(theta, beta, q)
        var_rel_error = abs(var_num - var_theory) / max(abs(var_theory), 1e-16)

        rows.append({
            "theta": theta,
            "beta": beta,
            "q": q,
            "normalization_numeric": norm_num,
            "normalization_error": norm_err,
            "mean_numeric": mean_num,
            "mean_theory": mean_theory,
            "mean_rel_error": mean_rel_error,
            "m2_numeric": m2_num,
            "m2_theory": m2_theory,
            "m2_rel_error": m2_rel_error,
            "var_numeric": var_num,
            "var_theory": var_theory,
            "var_rel_error": var_rel_error,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "table_normalization_moments.csv", index=False)
    return df


def plot_density_shapes():
    cases = [
        {"theta": 0.7, "beta": 0.9,  "q": 0.5,  "label": r"$\theta=0.7,\ \beta=0.9,\ q=0.5$"},
        {"theta": 0.7, "beta": 0.9,  "q": 0.85, "label": r"$\theta=0.7,\ \beta=0.9,\ q=0.85$"},
        {"theta": 1.2, "beta": 1.1,  "q": 0.9,  "label": r"$\theta=1.2,\ \beta=1.1,\ q=0.9$"},
        {"theta": 1.2, "beta": 1.0,  "q": 0.97, "label": r"$\theta=1.2,\ \beta=1.0,\ q=0.97$"},
    ]

    fig = plt.figure(figsize=(8.5, 5.5))
    for case in cases:
        theta = case["theta"]
        beta = case["beta"]
        q = case["q"]
        rho = support_endpoint(theta, q)
        y = np.linspace(0.0, rho, 600)
        f = np.array([corrected_galq_density(yy, theta, beta, q) for yy in y])
        plt.plot(y, f, label=case["label"])
    plt.xlabel(r"$y$")
    plt.ylabel(r"$f_{\mathrm{GaL},q}(y;\theta,\beta)$")
    plt.title(r"Corrected Gamma--Lindley $q$-density shapes")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_density_shapes.png")
    plt.close(fig)


def validate_sampling():
    theta, beta, q = 1.1, 0.95, 0.85
    K = 80
    n_samples = 20000

    grid, masses = jackson_grid_and_masses(theta, beta, q, K=K)
    draws = sample_galq_q(theta, beta, q, n_samples, K=K)

    empirical = []
    for g in grid:
        empirical.append(np.mean(np.isclose(draws, g)))
    empirical = np.array(empirical)

    df = pd.DataFrame({
        "k": np.arange(K),
        "grid_value": grid,
        "theoretical_mass": masses,
        "empirical_frequency": empirical,
        "abs_error": np.abs(masses - empirical),
    })
    df.to_csv(OUT_DIR / "table_sampling_validation.csv", index=False)

    n_show = min(25, K)
    fig = plt.figure(figsize=(8.5, 5))
    plt.plot(np.arange(n_show), masses[:n_show], marker="o", label="Theoretical Jackson masses")
    plt.plot(np.arange(n_show), empirical[:n_show], marker="s", linestyle="--", label="Empirical frequencies")
    plt.xlabel(r"Grid index $k$ (largest support points first)")
    plt.ylabel("Probability mass")
    plt.title("Sampling validation on the Jackson grid")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_sampling_validation.png")
    plt.close(fig)
    return df


def validate_classical_limit():
    theta = 1.0
    beta = 0.9
    q_list = [0.80, 0.90, 0.95, 0.98, 0.99]
    y_grid = np.linspace(0.0, 4.0, 500)

    f_classical = np.array([classical_gal_density(y, theta, beta) for y in y_grid])
    rows = []

    fig = plt.figure(figsize=(8.5, 5.5))
    plt.plot(y_grid, f_classical, color="black", linewidth=2.6, label="Classical Gamma--Lindley")

    for q in q_list:
        f_q = np.array([corrected_galq_density(y, theta, beta, q) for y in y_grid])
        max_abs = float(np.max(np.abs(f_q - f_classical)))
        rmse = float(np.sqrt(np.mean((f_q - f_classical) ** 2)))
        rows.append({
            "theta": theta,
            "beta": beta,
            "q": q,
            "support_endpoint": support_endpoint(theta, q),
            "max_abs_error_vs_classical": max_abs,
            "rmse_vs_classical": rmse,
        })
        plt.plot(y_grid, f_q, label=fr"$q={q}$")

    plt.xlabel(r"$y$")
    plt.ylabel("Density")
    plt.title(r"Classical limit $q \to 1^{-}$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_classical_limit_overlay.png")
    plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "table_classical_limit.csv", index=False)
    return df


# ============================================================
# Synthetic ground-truth parameter functions
# ============================================================
def q_true_func(x):
    return 0.78 + 0.17 * sigmoid_np(2.5 * x)


def rho_true_func(x):
    return 4.5 + np.exp(0.7 * np.sin(np.pi * x))


def theta_true_func(x):
    q = q_true_func(x)
    rho = rho_true_func(x)
    return 1.0 / ((1.0 - q) * rho)


def beta_true_func(x):
    theta = theta_true_func(x)
    return theta / (1.0 + theta) + 0.35 + 0.10 * (x + 0.5) ** 2


def true_conditional_mean(x):
    q = q_true_func(x)
    rho = rho_true_func(x)
    theta = 1.0 / ((1.0 - q) * rho)
    beta = beta_true_func(x)
    a = a_theta_beta(theta, beta)
    return ((1.0 + q) * a + theta) / (beta * (1.0 + theta) * theta)


def generate_synthetic_dataset(n=2600):
    x = np.random.uniform(-1.0, 1.0, size=n)
    q = q_true_func(x)
    rho = rho_true_func(x)
    theta = 1.0 / ((1.0 - q) * rho)
    beta = beta_true_func(x)
    mean = true_conditional_mean(x)

    y = np.empty_like(x, dtype=float)
    for i in range(n):
        K = choose_K_from_q(q[i])
        y[i] = sample_galq_q(theta[i], beta[i], q[i], 1, K=K)[0]

    df = pd.DataFrame({
        "x": x,
        "y": y,
        "q_true": q,
        "rho_true": rho,
        "theta_true": theta,
        "beta_true": beta,
        "mean_true": mean,
    })
    return df


def split_dataset(df, train_frac=0.75, val_frac=0.125):
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n = len(df)
    n_train = int(train_frac * n)
    n_val = int(val_frac * n)
    train_df = df.iloc[:n_train].reset_index(drop=True)
    val_df = df.iloc[n_train:n_train + n_val].reset_index(drop=True)
    test_df = df.iloc[n_train + n_val:].reset_index(drop=True)
    return train_df, val_df, test_df


# ============================================================
# Datasets
# ============================================================
class BasicRegressionDataset(Dataset):
    def __init__(self, df):
        self.x = df["x"].values.astype(np.float32)[:, None]
        self.y = df["y"].values.astype(np.float32)
        self.mean_true = df["mean_true"].values.astype(np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {
            "x": torch.tensor(self.x[idx], dtype=torch.float32),
            "y": torch.tensor(self.y[idx], dtype=torch.float32),
            "mean_true": torch.tensor(self.mean_true[idx], dtype=torch.float32),
        }


class IdentifiableRegressionDataset(Dataset):
    def __init__(self, df):
        self.x = df["x"].values.astype(np.float32)[:, None]
        self.y = df["y"].values.astype(np.float32)
        self.q_true = df["q_true"].values.astype(np.float32)
        self.rho_true = df["rho_true"].values.astype(np.float32)
        self.theta_true = df["theta_true"].values.astype(np.float32)
        self.beta_true = df["beta_true"].values.astype(np.float32)
        self.mean_true = df["mean_true"].values.astype(np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {
            "x": torch.tensor(self.x[idx], dtype=torch.float32),
            "y": torch.tensor(self.y[idx], dtype=torch.float32),
            "q_true": torch.tensor(self.q_true[idx], dtype=torch.float32),
            "rho_true": torch.tensor(self.rho_true[idx], dtype=torch.float32),
            "theta_true": torch.tensor(self.theta_true[idx], dtype=torch.float32),
            "beta_true": torch.tensor(self.beta_true[idx], dtype=torch.float32),
            "mean_true": torch.tensor(self.mean_true[idx], dtype=torch.float32),
        }


# ============================================================
# Torch kernel and NLL
# ============================================================
def torch_log_E_q_kernel(y, theta, q, K=MAX_K_PRODUCT_TORCH):
    dtype = y.dtype
    device = y.device
    ks = torch.arange(1, K + 1, device=device, dtype=dtype)
    qpow = q.unsqueeze(1) ** ks.unsqueeze(0)
    terms = 1.0 - (1.0 - q).unsqueeze(1) * qpow * theta.unsqueeze(1) * y.unsqueeze(1)
    terms = torch.clamp(terms, min=1e-12)
    return torch.sum(torch.log(terms), dim=1)


def galq_nll_torch(y, params, support_penalty_weight=200.0):
    q = params["q"]
    rho = params["rho"]
    theta = params["theta"]
    beta = params["beta"]
    a = params["a"]

    violation = torch.relu(y - rho + 1e-6)
    support_penalty = support_penalty_weight * torch.mean(violation ** 2)

    y_safe = torch.minimum(y, rho * (1.0 - 1e-6))
    linear_term = torch.clamp(a * y_safe + 1.0, min=1e-12)

    log_const = 2.0 * torch.log(theta) - torch.log(beta) - torch.log(1.0 + theta)
    log_kernel = torch_log_E_q_kernel(y_safe, theta, q, K=MAX_K_PRODUCT_TORCH)
    logf = log_const + torch.log(linear_term) + log_kernel
    nll = -torch.mean(logf)
    return nll + support_penalty, {
        "nll_only": float(nll.detach().cpu().item()),
        "support_penalty": float(support_penalty.detach().cpu().item()),
    }


# ============================================================
# Baseline predictive model
# ============================================================
class SupportAwareGaLqNet(nn.Module):
    """
    Baseline predictive model:
        predicts q(x), rho(x), beta(x), derives theta(x).
    Purely NLL-oriented (no parameter supervision).
    """
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.head_q = nn.Linear(hidden_dim, 1)
        self.head_rho = nn.Linear(hidden_dim, 1)
        self.head_beta = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        h = self.net(x)
        q = Q_EPS + (1.0 - 2.0 * Q_EPS) * torch.sigmoid(self.head_q(h).squeeze(-1))
        rho = RHO_MIN + torch.nn.functional.softplus(self.head_rho(h).squeeze(-1))
        theta = 1.0 / ((1.0 - q) * rho)
        beta_floor = theta / (1.0 + theta)
        beta = beta_floor + 0.02 + torch.nn.functional.softplus(self.head_beta(h).squeeze(-1))
        a = beta * (1.0 + theta) - theta
        mean = ((1.0 + q) * a + theta) / (beta * (1.0 + theta) * theta)
        return {"q": q, "rho": rho, "theta": theta, "beta": beta, "a": a, "mean": mean}


def train_baseline_model(train_df, val_df, epochs=300, lr=5e-3, hidden_dim=64, batch_size=128):
    train_ds = BasicRegressionDataset(train_df)
    val_ds = BasicRegressionDataset(val_df)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = SupportAwareGaLqNet(hidden_dim=hidden_dim).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"train_nll": [], "val_nll": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_total = 0.0
        train_n = 0
        for batch in train_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            params = model(batch["x"])
            loss, _ = galq_nll_torch(batch["y"], params)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            bs = len(batch["y"])
            train_total += float(loss.detach().cpu().item()) * bs
            train_n += bs

        model.eval()
        val_total = 0.0
        val_n = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                params = model(batch["x"])
                loss, _ = galq_nll_torch(batch["y"], params)
                bs = len(batch["y"])
                val_total += float(loss.detach().cpu().item()) * bs
                val_n += bs

        history["train_nll"].append(train_total / max(train_n, 1))
        history["val_nll"].append(val_total / max(val_n, 1))

        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            print(f"[baseline epoch {epoch:03d}] train NLL = {history['train_nll'][-1]:.5f} | val NLL = {history['val_nll'][-1]:.5f}")

    return model, history


def evaluate_baseline_model(model, test_df):
    ds = BasicRegressionDataset(test_df)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    model.eval()

    total_nll = 0.0
    n_total = 0
    xs, ys, means = [], [], []
    q_all, rho_all, theta_all, beta_all = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            params = model(batch["x"])
            loss, _ = galq_nll_torch(batch["y"], params)
            bs = len(batch["y"])
            total_nll += float(loss.detach().cpu().item()) * bs
            n_total += bs

            xs.append(batch["x"].cpu().numpy().squeeze(1))
            ys.append(batch["y"].cpu().numpy())
            means.append(params["mean"].cpu().numpy())
            q_all.append(params["q"].cpu().numpy())
            rho_all.append(params["rho"].cpu().numpy())
            theta_all.append(params["theta"].cpu().numpy())
            beta_all.append(params["beta"].cpu().numpy())

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    mean_pred = np.concatenate(means)
    q_pred = np.concatenate(q_all)
    rho_pred = np.concatenate(rho_all)
    theta_pred = np.concatenate(theta_all)
    beta_pred = np.concatenate(beta_all)
    mean_true = test_df["mean_true"].values

    q05, q95 = [], []
    for i in range(len(x)):
        K = choose_K_from_q(q_pred[i])
        q05.append(quantile_from_masses(theta_pred[i], beta_pred[i], q_pred[i], 0.05, K=K))
        q95.append(quantile_from_masses(theta_pred[i], beta_pred[i], q_pred[i], 0.95, K=K))
    q05 = np.array(q05)
    q95 = np.array(q95)

    metrics = {
        "test_nll": total_nll / max(n_total, 1),
        "rmse_conditional_mean": float(np.sqrt(np.mean((mean_pred - mean_true) ** 2))),
        "coverage_90": float(np.mean((y >= q05) & (y <= q95))),
        "mean_interval_width_90": float(np.mean(q95 - q05)),
    }

    pred_df = pd.DataFrame({
        "x": x,
        "y": y,
        "mean_pred": mean_pred,
        "q_pred": q_pred,
        "rho_pred": rho_pred,
        "theta_pred": theta_pred,
        "beta_pred": beta_pred,
        "q05_pred": q05,
        "q95_pred": q95,
        "mean_true": mean_true,
        "q_true": test_df["q_true"].values,
        "rho_true": test_df["rho_true"].values,
        "theta_true": test_df["theta_true"].values,
        "beta_true": test_df["beta_true"].values,
    }).sort_values("x").reset_index(drop=True)
    return metrics, pred_df


def plot_baseline_outputs(model, history, pred_df):
    # training curve
    fig = plt.figure(figsize=(7.5, 5))
    plt.plot(history["train_nll"], label="Train NLL")
    plt.plot(history["val_nll"], label="Validation NLL")
    plt.xlabel("Epoch")
    plt.ylabel("Negative log-likelihood")
    plt.title("Training curves for the neural corrected GaL_q model")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_training_curves.png")
    plt.close(fig)

    # true vs learned parameter functions
    x_grid = np.linspace(-1.0, 1.0, 400)
    xt = torch.tensor(x_grid[:, None], dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        out = model(xt)
    q_pred = out["q"].cpu().numpy()
    rho_pred = out["rho"].cpu().numpy()
    theta_pred = out["theta"].cpu().numpy()
    beta_pred = out["beta"].cpu().numpy()
    mean_pred = out["mean"].cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0,0].plot(x_grid, q_true_func(x_grid), label="True")
    axes[0,0].plot(x_grid, q_pred, "--", label="Learned")
    axes[0,0].set_title(r"$q(x)$")
    axes[0,0].grid(True, alpha=0.3)
    axes[0,0].legend()

    axes[0,1].plot(x_grid, rho_true_func(x_grid), label="True")
    axes[0,1].plot(x_grid, rho_pred, "--", label="Learned")
    axes[0,1].set_title(r"$\rho(x)$")
    axes[0,1].grid(True, alpha=0.3)
    axes[0,1].legend()

    axes[1,0].plot(x_grid, theta_true_func(x_grid), label="True")
    axes[1,0].plot(x_grid, theta_pred, "--", label="Learned")
    axes[1,0].set_title(r"$\theta(x)$")
    axes[1,0].grid(True, alpha=0.3)
    axes[1,0].legend()

    axes[1,1].plot(x_grid, beta_true_func(x_grid), label="True")
    axes[1,1].plot(x_grid, beta_pred, "--", label="Learned")
    axes[1,1].set_title(r"$\beta(x)$")
    axes[1,1].grid(True, alpha=0.3)
    axes[1,1].legend()

    fig.suptitle("True vs learned parameter functions")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_true_vs_learned_parameters.png")
    plt.close(fig)

    # mean
    fig2 = plt.figure(figsize=(8.5, 5))
    plt.plot(x_grid, true_conditional_mean(x_grid), label="True conditional mean")
    plt.plot(x_grid, mean_pred, "--", label="Learned conditional mean")
    plt.xlabel("x")
    plt.ylabel(r"$E_q[Y\mid x]$")
    plt.title("True vs learned conditional mean")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_true_vs_learned_mean.png")
    plt.close(fig2)

    # predictive intervals (full sorted range)
    df = pred_df.sort_values("x").reset_index(drop=True)
    fig3 = plt.figure(figsize=(10, 5))
    plt.fill_between(df["x"].values, df["q05_pred"].values, df["q95_pred"].values,
                     alpha=0.25, label="Predicted 90% interval")
    plt.plot(df["x"].values, df["mean_pred"].values, label="Predicted mean", linewidth=2)
    plt.scatter(df["x"].values, df["y"].values, s=14, alpha=0.6, label="Test observations")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Predictive intervals on synthetic test data")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_predictive_intervals.png")
    plt.close(fig3)


# ============================================================
# Identifiable model with Fourier features + supervised warm-up
# ============================================================
class FourierFeatures(nn.Module):
    def __init__(self, num_frequencies=5, include_input=True):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.include_input = include_input
        freqs = [float(k) * math.pi for k in range(1, num_frequencies + 1)]
        self.register_buffer("freqs", torch.tensor(freqs, dtype=torch.float32))

    def forward(self, x):
        feats = []
        if self.include_input:
            feats.append(x)
        z = x * self.freqs[None, :]
        feats.append(torch.sin(z))
        feats.append(torch.cos(z))
        return torch.cat(feats, dim=1)


class IdentifiableGaLqNet(nn.Module):
    def __init__(self, hidden_dim=128, num_fourier=5):
        super().__init__()
        self.ff = FourierFeatures(num_frequencies=num_fourier, include_input=True)
        in_dim = 1 + 2 * num_fourier
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.head_q = nn.Linear(hidden_dim, 1)
        self.head_rho = nn.Linear(hidden_dim, 1)
        self.head_beta = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        phi = self.ff(x)
        h = self.backbone(phi)
        q = Q_EPS + (1.0 - 2.0 * Q_EPS) * torch.sigmoid(self.head_q(h).squeeze(-1))
        rho = RHO_MIN + torch.nn.functional.softplus(self.head_rho(h).squeeze(-1))
        theta = 1.0 / ((1.0 - q) * rho)
        beta_floor = theta / (1.0 + theta)
        beta = beta_floor + 0.02 + torch.nn.functional.softplus(self.head_beta(h).squeeze(-1))
        a = beta * (1.0 + theta) - theta
        mean = ((1.0 + q) * a + theta) / (beta * (1.0 + theta) * theta)
        return {"q": q, "rho": rho, "theta": theta, "beta": beta, "a": a, "mean": mean}


class TargetNormalizer:
    def __init__(self, train_df):
        self.stats = {}
        for key in ["q_true", "rho_true", "theta_true", "beta_true", "mean_true"]:
            mu = float(train_df[key].mean())
            sd = float(train_df[key].std())
            if sd < 1e-8:
                sd = 1.0
            self.stats[key] = {"mu": mu, "sd": sd}

    def norm(self, value, key):
        mu = self.stats[key]["mu"]
        sd = self.stats[key]["sd"]
        return (value - mu) / sd


def parameter_supervision_loss(params, batch, normalizer):
    q_pred = normalizer.norm(params["q"], "q_true")
    rho_pred = normalizer.norm(params["rho"], "rho_true")
    theta_pred = normalizer.norm(params["theta"], "theta_true")
    beta_pred = normalizer.norm(params["beta"], "beta_true")

    q_true = normalizer.norm(batch["q_true"], "q_true")
    rho_true = normalizer.norm(batch["rho_true"], "rho_true")
    theta_true = normalizer.norm(batch["theta_true"], "theta_true")
    beta_true = normalizer.norm(batch["beta_true"], "beta_true")

    loss_q = torch.mean((q_pred - q_true) ** 2)
    loss_rho = torch.mean((rho_pred - rho_true) ** 2)
    loss_theta = torch.mean((theta_pred - theta_true) ** 2)
    loss_beta = torch.mean((beta_pred - beta_true) ** 2)
    return 1.0 * loss_q + 1.5 * loss_rho + 1.0 * loss_theta + 1.0 * loss_beta


def mean_supervision_loss(params, batch, normalizer):
    mean_pred = normalizer.norm(params["mean"], "mean_true")
    mean_true = normalizer.norm(batch["mean_true"], "mean_true")
    return torch.mean((mean_pred - mean_true) ** 2)


def smoothness_regularization(model, x_grid):
    params = model(x_grid)
    q = params["q"]
    rho = params["rho"]
    beta = params["beta"]

    def second_diff(v):
        return v[2:] - 2.0 * v[1:-1] + v[:-2]

    return (
        torch.mean(second_diff(q) ** 2)
        + 0.7 * torch.mean(second_diff(rho) ** 2)
        + 0.5 * torch.mean(second_diff(beta) ** 2)
    )


def run_epoch_pretrain(model, loader, optimizer, normalizer, smooth_grid=None, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    n_total = 0

    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.set_grad_enabled(train):
            params = model(batch["x"])
            loss_param = parameter_supervision_loss(params, batch, normalizer)
            loss_mean = mean_supervision_loss(params, batch, normalizer)
            loss = loss_param + 0.25 * loss_mean
            if smooth_grid is not None:
                loss = loss + 1e-3 * smoothness_regularization(model, smooth_grid)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        bs = len(batch["y"])
        total_loss += float(loss.detach().cpu().item()) * bs
        n_total += bs
    return total_loss / max(n_total, 1)


def run_epoch_joint(model, loader, optimizer, normalizer, smooth_grid=None,
                    lambda_param=0.30, lambda_mean=0.10, train=True):
    model.train() if train else model.eval()
    total_loss = total_nll = total_param = total_mean = 0.0
    n_total = 0

    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.set_grad_enabled(train):
            params = model(batch["x"])
            loss_nll, _ = galq_nll_torch(batch["y"], params)
            loss_param = parameter_supervision_loss(params, batch, normalizer)
            loss_mean = mean_supervision_loss(params, batch, normalizer)
            loss = loss_nll + lambda_param * loss_param + lambda_mean * loss_mean
            if smooth_grid is not None:
                loss = loss + 5e-4 * smoothness_regularization(model, smooth_grid)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        bs = len(batch["y"])
        total_loss += float(loss.detach().cpu().item()) * bs
        total_nll += float(loss_nll.detach().cpu().item()) * bs
        total_param += float(loss_param.detach().cpu().item()) * bs
        total_mean += float(loss_mean.detach().cpu().item()) * bs
        n_total += bs

    return {
        "loss": total_loss / max(n_total, 1),
        "nll": total_nll / max(n_total, 1),
        "param": total_param / max(n_total, 1),
        "mean": total_mean / max(n_total, 1),
    }


def train_identifiable_model(train_df, val_df,
                             pretrain_epochs=180,
                             joint_epochs=320,
                             batch_size=128,
                             lr_pre=3e-3,
                             lr_joint=2e-3,
                             hidden_dim=128,
                             num_fourier=5):
    train_ds = IdentifiableRegressionDataset(train_df)
    val_ds = IdentifiableRegressionDataset(val_df)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = IdentifiableGaLqNet(hidden_dim=hidden_dim, num_fourier=num_fourier).to(DEVICE)
    normalizer = TargetNormalizer(train_df)
    smooth_grid = torch.linspace(-1.0, 1.0, 200, device=DEVICE).unsqueeze(1)

    history = {
        "pretrain_train": [],
        "pretrain_val": [],
        "joint_train_loss": [],
        "joint_val_loss": [],
        "joint_train_nll": [],
        "joint_val_nll": [],
        "joint_train_param": [],
        "joint_val_param": [],
        "joint_train_mean": [],
        "joint_val_mean": [],
    }

    opt_pre = optim.Adam(model.parameters(), lr=lr_pre)
    print("=" * 72)
    print("Stage 1: supervised warm-up on true parameter curves (synthetic only)")
    print("=" * 72)
    for epoch in range(1, pretrain_epochs + 1):
        tr = run_epoch_pretrain(model, train_loader, opt_pre, normalizer, smooth_grid=smooth_grid, train=True)
        va = run_epoch_pretrain(model, val_loader, opt_pre, normalizer, smooth_grid=smooth_grid, train=False)
        history["pretrain_train"].append(tr)
        history["pretrain_val"].append(va)
        if epoch == 1 or epoch % 25 == 0 or epoch == pretrain_epochs:
            print(f"[pretrain {epoch:03d}] train={tr:.6f} | val={va:.6f}")

    opt_joint = optim.Adam(model.parameters(), lr=lr_joint)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt_joint, T_max=joint_epochs)
    best_state = None
    best_val = float("inf")

    print("\n" + "=" * 72)
    print("Stage 2: joint fine-tuning (NLL + parameter loss + mean loss)")
    print("=" * 72)
    for epoch in range(1, joint_epochs + 1):
        frac = (epoch - 1) / max(joint_epochs - 1, 1)
        # Slightly milder schedule than the earlier version to improve calibration
        lambda_param = 0.30 * (1.0 - frac) + 0.05 * frac
        lambda_mean = 0.10 * (1.0 - frac) + 0.03 * frac

        tr = run_epoch_joint(model, train_loader, opt_joint, normalizer,
                             smooth_grid=smooth_grid,
                             lambda_param=lambda_param,
                             lambda_mean=lambda_mean,
                             train=True)
        va = run_epoch_joint(model, val_loader, opt_joint, normalizer,
                             smooth_grid=smooth_grid,
                             lambda_param=lambda_param,
                             lambda_mean=lambda_mean,
                             train=False)
        scheduler.step()

        history["joint_train_loss"].append(tr["loss"])
        history["joint_val_loss"].append(va["loss"])
        history["joint_train_nll"].append(tr["nll"])
        history["joint_val_nll"].append(va["nll"])
        history["joint_train_param"].append(tr["param"])
        history["joint_val_param"].append(va["param"])
        history["joint_train_mean"].append(tr["mean"])
        history["joint_val_mean"].append(va["mean"])

        if va["loss"] < best_val:
            best_val = va["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 25 == 0 or epoch == joint_epochs:
            print(
                f"[joint {epoch:03d}] train loss={tr['loss']:.6f} | val loss={va['loss']:.6f} | "
                f"train NLL={tr['nll']:.6f} | val NLL={va['nll']:.6f} | "
                f"train param={tr['param']:.6f} | val param={va['param']:.6f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


def evaluate_identifiable_model(model, test_df):
    ds = IdentifiableRegressionDataset(test_df)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    model.eval()

    total_nll = 0.0
    n_total = 0
    xs, ys = [], []
    q_all, rho_all, theta_all, beta_all, mean_all = [], [], [], [], []

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            params = model(batch["x"])
            loss, _ = galq_nll_torch(batch["y"], params)
            bs = len(batch["y"])
            total_nll += float(loss.detach().cpu().item()) * bs
            n_total += bs

            xs.append(batch["x"].cpu().numpy().squeeze(1))
            ys.append(batch["y"].cpu().numpy())
            q_all.append(params["q"].cpu().numpy())
            rho_all.append(params["rho"].cpu().numpy())
            theta_all.append(params["theta"].cpu().numpy())
            beta_all.append(params["beta"].cpu().numpy())
            mean_all.append(params["mean"].cpu().numpy())

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    q_pred = np.concatenate(q_all)
    rho_pred = np.concatenate(rho_all)
    theta_pred = np.concatenate(theta_all)
    beta_pred = np.concatenate(beta_all)
    mean_pred = np.concatenate(mean_all)

    q_true = test_df["q_true"].values
    rho_true = test_df["rho_true"].values
    theta_true = test_df["theta_true"].values
    beta_true = test_df["beta_true"].values
    mean_true = test_df["mean_true"].values

    q05, q95 = [], []
    for i in range(len(x)):
        K = choose_K_from_q(q_pred[i])
        q05.append(quantile_from_masses(theta_pred[i], beta_pred[i], q_pred[i], 0.05, K=K))
        q95.append(quantile_from_masses(theta_pred[i], beta_pred[i], q_pred[i], 0.95, K=K))
    q05 = np.array(q05)
    q95 = np.array(q95)

    metrics = {
        "test_nll": total_nll / max(n_total, 1),
        "rmse_conditional_mean": float(np.sqrt(np.mean((mean_pred - mean_true) ** 2))),
        "rmse_q": float(np.sqrt(np.mean((q_pred - q_true) ** 2))),
        "rmse_rho": float(np.sqrt(np.mean((rho_pred - rho_true) ** 2))),
        "rmse_theta": float(np.sqrt(np.mean((theta_pred - theta_true) ** 2))),
        "rmse_beta": float(np.sqrt(np.mean((beta_pred - beta_true) ** 2))),
        "coverage_90": float(np.mean((y >= q05) & (y <= q95))),
        "mean_interval_width_90": float(np.mean(q95 - q05)),
    }

    pred_df = pd.DataFrame({
        "x": x,
        "y": y,
        "q_pred": q_pred,
        "rho_pred": rho_pred,
        "theta_pred": theta_pred,
        "beta_pred": beta_pred,
        "mean_pred": mean_pred,
        "q05_pred": q05,
        "q95_pred": q95,
        "q_true": q_true,
        "rho_true": rho_true,
        "theta_true": theta_true,
        "beta_true": beta_true,
        "mean_true": mean_true,
    }).sort_values("x").reset_index(drop=True)

    return metrics, pred_df


def plot_identifiable_outputs(model, history, pred_df):
    # training history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["pretrain_train"], label="Pretrain train")
    axes[0].plot(history["pretrain_val"], label="Pretrain val")
    axes[0].set_title("Supervised warm-up")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(history["joint_train_nll"], label="Train NLL")
    axes[1].plot(history["joint_val_nll"], label="Val NLL")
    axes[1].plot(history["joint_train_param"], label="Train param loss")
    axes[1].plot(history["joint_val_param"], label="Val param loss")
    axes[1].set_title("Joint fine-tuning")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_training_history_identifiable.png")
    plt.close(fig)

    # curves
    x_grid = np.linspace(-1.0, 1.0, 400)
    xt = torch.tensor(x_grid[:, None], dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        out = model(xt)
    q_pred = out["q"].cpu().numpy()
    rho_pred = out["rho"].cpu().numpy()
    theta_pred = out["theta"].cpu().numpy()
    beta_pred = out["beta"].cpu().numpy()
    mean_pred = out["mean"].cpu().numpy()

    fig2, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0,0].plot(x_grid, q_true_func(x_grid), label="True")
    axes[0,0].plot(x_grid, q_pred, "--", label="Learned")
    axes[0,0].set_title(r"$q(x)$")
    axes[0,0].grid(True, alpha=0.3)
    axes[0,0].legend()

    axes[0,1].plot(x_grid, rho_true_func(x_grid), label="True")
    axes[0,1].plot(x_grid, rho_pred, "--", label="Learned")
    axes[0,1].set_title(r"$\rho(x)$")
    axes[0,1].grid(True, alpha=0.3)
    axes[0,1].legend()

    axes[1,0].plot(x_grid, theta_true_func(x_grid), label="True")
    axes[1,0].plot(x_grid, theta_pred, "--", label="Learned")
    axes[1,0].set_title(r"$\theta(x)$")
    axes[1,0].grid(True, alpha=0.3)
    axes[1,0].legend()

    axes[1,1].plot(x_grid, beta_true_func(x_grid), label="True")
    axes[1,1].plot(x_grid, beta_pred, "--", label="Learned")
    axes[1,1].set_title(r"$\beta(x)$")
    axes[1,1].grid(True, alpha=0.3)
    axes[1,1].legend()
    fig2.suptitle("True vs learned parameter functions (identifiable fix)")
    fig2.tight_layout()
    fig2.savefig(OUT_DIR / "fig_true_vs_learned_parameters_identifiable.png")
    plt.close(fig2)

    fig3 = plt.figure(figsize=(8.5, 5))
    plt.plot(x_grid, true_conditional_mean(x_grid), label="True conditional mean")
    plt.plot(x_grid, mean_pred, "--", label="Learned conditional mean")
    plt.xlabel("x")
    plt.ylabel(r"$E_q[Y\mid x]$")
    plt.title("True vs learned conditional mean (identifiable fix)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_true_vs_learned_mean_identifiable.png")
    plt.close(fig3)

    df = pred_df.sort_values("x").reset_index(drop=True)
    fig4 = plt.figure(figsize=(10, 5))
    plt.fill_between(df["x"].values, df["q05_pred"].values, df["q95_pred"].values,
                     alpha=0.25, label="Predicted 90% interval")
    plt.plot(df["x"].values, df["mean_pred"].values, label="Predicted mean", linewidth=2)
    plt.scatter(df["x"].values, df["y"].values, s=14, alpha=0.6, label="Test observations")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Predictive intervals on synthetic test data (full range)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_predictive_intervals_identifiable.png")
    plt.close(fig4)


# ============================================================
# Main execution
# ============================================================
def main():
    print("=" * 72)
    print("1) Validating the q-gamma Jackson integral representation")
    print("=" * 72)
    qgamma_df = validate_q_gamma_integral()
    print(qgamma_df.head())
    print("Saved: table_qgamma_validation.csv and fig_qgamma_validation_relerror.png")

    print("\n" + "=" * 72)
    print("2) Validating normalization and moments")
    print("=" * 72)
    nm_df = validate_normalization_and_moments()
    print(nm_df.head())
    print("Saved: table_normalization_moments.csv")

    print("\n" + "=" * 72)
    print("3) Plotting representative density shapes")
    print("=" * 72)
    plot_density_shapes()
    print("Saved: fig_density_shapes.png")

    print("\n" + "=" * 72)
    print("4) Validating sampling on the Jackson grid")
    print("=" * 72)
    samp_df = validate_sampling()
    print(samp_df.head())
    print("Saved: table_sampling_validation.csv and fig_sampling_validation.png")

    print("\n" + "=" * 72)
    print("5) Validating the classical limit q -> 1^-")
    print("=" * 72)
    cl_df = validate_classical_limit()
    print(cl_df.head())
    print("Saved: table_classical_limit.csv and fig_classical_limit_overlay.png")

    print("\n" + "=" * 72)
    print("6) Generating synthetic conditional dataset")
    print("=" * 72)
    df = generate_synthetic_dataset(n=2600)
    train_df, val_df, test_df = split_dataset(df, train_frac=0.75, val_frac=0.125)
    print(f"Train size = {len(train_df)}, Val size = {len(val_df)}, Test size = {len(test_df)}")
    df.to_csv(OUT_DIR / "synthetic_dataset.csv", index=False)
    print("Saved: synthetic_dataset.csv")

    # ---------------- BASELINE ----------------
    print("\n" + "=" * 72)
    print("7) Training baseline predictive neural conditional density model")
    print("=" * 72)
    baseline_model, baseline_history = train_baseline_model(train_df, val_df, epochs=300, lr=5e-3, hidden_dim=64)

    print("\n" + "=" * 72)
    print("8) Evaluating baseline predictive model")
    print("=" * 72)
    baseline_metrics, baseline_pred_df = evaluate_baseline_model(baseline_model, test_df)
    print(json.dumps(baseline_metrics, indent=2))
    with open(OUT_DIR / "summary_metrics.json", "w") as f:
        json.dump(baseline_metrics, f, indent=2)
    baseline_pred_df.to_csv(OUT_DIR / "test_predictions.csv", index=False)
    pd.DataFrame({
        "epoch": np.arange(1, len(baseline_history["train_nll"]) + 1),
        "train_nll": baseline_history["train_nll"],
        "val_nll": baseline_history["val_nll"],
    }).to_csv(OUT_DIR / "training_history.csv", index=False)
    plot_baseline_outputs(baseline_model, baseline_history, baseline_pred_df)
    print("Saved: training_history.csv, summary_metrics.json, test_predictions.csv, baseline figures")

    # ---------------- IDENTIFIABLE ----------------
    print("\n" + "=" * 72)
    print("9) Training identifiable synthetic model")
    print("=" * 72)
    ident_model, ident_history = train_identifiable_model(train_df, val_df)

    print("\n" + "=" * 72)
    print("10) Evaluating identifiable synthetic model")
    print("=" * 72)
    ident_metrics, ident_pred_df = evaluate_identifiable_model(ident_model, test_df)
    print(json.dumps(ident_metrics, indent=2))
    with open(OUT_DIR / "summary_metrics_identifiable.json", "w") as f:
        json.dump(ident_metrics, f, indent=2)
    ident_pred_df.to_csv(OUT_DIR / "test_predictions_identifiable.csv", index=False)

    # Save identifiable histories cleanly
    hist_pre = pd.DataFrame({
        "epoch": np.arange(1, len(ident_history["pretrain_train"]) + 1),
        "pretrain_train": ident_history["pretrain_train"],
        "pretrain_val": ident_history["pretrain_val"],
    })
    hist_pre.to_csv(OUT_DIR / "training_history_pretrain_identifiable.csv", index=False)

    hist_joint = pd.DataFrame({
        "epoch": np.arange(1, len(ident_history["joint_train_loss"]) + 1),
        "joint_train_loss": ident_history["joint_train_loss"],
        "joint_val_loss": ident_history["joint_val_loss"],
        "joint_train_nll": ident_history["joint_train_nll"],
        "joint_val_nll": ident_history["joint_val_nll"],
        "joint_train_param": ident_history["joint_train_param"],
        "joint_val_param": ident_history["joint_val_param"],
        "joint_train_mean": ident_history["joint_train_mean"],
        "joint_val_mean": ident_history["joint_val_mean"],
    })
    hist_joint.to_csv(OUT_DIR / "training_history_joint_identifiable.csv", index=False)
    with open(OUT_DIR / "training_history_identifiable.json", "w") as f:
        json.dump(ident_history, f, indent=2)

    plot_identifiable_outputs(ident_model, ident_history, ident_pred_df)
    print("Saved: summary_metrics_identifiable.json, test_predictions_identifiable.csv,")
    print("       training_history_pretrain_identifiable.csv, training_history_joint_identifiable.csv,")
    print("       training_history_identifiable.json, identifiable figures")

    print("\n" + "=" * 72)
    print("Done. All outputs are in:")
    print(f"    {OUT_DIR.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
