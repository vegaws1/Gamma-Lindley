#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
revision_experiments.py

Additional baseline and real-data experiments:

  (A) Baseline comparison on SYNTHETIC data:
      Conditional Modified Gamma--Lindley q model vs deep distributional
      regression with Gamma, Weibull, Log-Normal and Generalized-Gamma
      response families (same MLP backbone, NLL training).

  (B) REAL-data application (scikit-learn diabetes, strictly positive target):
      Same set of models, evaluated with NLL, RMSE of the predictive mean,
      CRPS, 90% predictive-interval coverage and mean interval width.

  (C) Illustration of how the conditional GaL_q density varies with the
      covariate x (visualisation of the model equations, no fitting).

All randomness is seeded (SEED = 1234). Outputs (figures + CSV tables) are
written to the `outputs_revision/` directory at the repository root.
"""

import os, json, math, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from scipy import stats
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 1234
np.random.seed(SEED); random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device("cpu")
OUT = Path(__file__).resolve().parent.parent / "outputs_revision"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 220, "font.size": 11})

# ============================================================
# GaL_q kernel (mirrors the paper / code.txt)
# ============================================================
Q_EPS = 1e-3
RHO_MARGIN = 1.05
MAX_K_TORCH = 240
MAX_K_NUMPY = 2000

def choose_K(q, tol=1e-12, cap=MAX_K_NUMPY):
    q = float(q)
    if q <= 0 or q >= 1: return cap
    return min(max(100, int(np.ceil(np.log(tol)/np.log(q)))), cap)

def support_endpoint(theta, q): return 1.0/((1.0-q)*theta)
def a_tb(theta, beta): return beta*(1.0+theta) - theta

def q_gamma(alpha, q, K=MAX_K_NUMPY):
    ks = np.arange(K, dtype=float)
    log_num = np.sum(np.log1p(-q**(ks+1.0)))
    log_den = np.sum(np.log1p(-(q**(alpha+ks))))
    return float(np.exp((1.0-alpha)*np.log(1.0-q) + log_num - log_den))

def q_number(x, q): return (1.0 - q**x)/(1.0 - q)

def log_Eq_np(y, theta, q, K=None):
    if K is None: K = choose_K(q)
    rho = support_endpoint(theta, q)
    if y < 0 or y > rho: return -np.inf
    ks = np.arange(1, K+1, dtype=float)
    terms = np.maximum(1.0 - (1.0-q)*(q**ks)*theta*y, 1e-300)
    return float(np.sum(np.log(terms)))

def galq_density(y, theta, beta, q, K=None):
    rho = support_endpoint(theta, q)
    if y < 0 or y > rho: return 0.0
    a = a_tb(theta, beta)
    lv = log_Eq_np(y, theta, q, K=K)
    if np.isneginf(lv): return 0.0
    return (theta**2)/(beta*(1.0+theta))*(a*y+1.0)*np.exp(lv)

def jackson_grid_masses(theta, beta, q, K=None):
    if K is None: K = choose_K(q)
    rho = support_endpoint(theta, q)
    ks = np.arange(K, dtype=int)
    grid = rho*(q**ks)
    masses = np.array([(1.0-q)*rho*(q**k)*galq_density(grid[k], theta, beta, q, K=K) for k in ks])
    masses = np.maximum(masses, 0.0)
    Z = masses.sum()
    masses = masses/Z if Z > 0 else np.ones_like(masses)/len(masses)
    return grid, masses

def galq_theoretical_mean(theta, beta, q):
    a = a_tb(theta, beta)
    return ((1.0+q)*a + theta)/(beta*(1.0+theta)*theta)

def galq_quantile(theta, beta, q, tau, K=None):
    grid, masses = jackson_grid_masses(theta, beta, q, K=K)
    order = np.argsort(grid); g = grid[order]; m = masses[order]
    cdf = np.cumsum(m); idx = min(np.searchsorted(cdf, tau, side="left"), len(g)-1)
    return float(g[idx])

def galq_sample(theta, beta, q, n, K=None):
    grid, masses = jackson_grid_masses(theta, beta, q, K=K)
    return grid[np.random.choice(len(grid), size=n, replace=True, p=masses)]

# ============================================================
# Torch GaL_q NLL
# ============================================================
def torch_log_Eq(y, theta, q, K=MAX_K_TORCH):
    ks = torch.arange(1, K+1, device=y.device, dtype=y.dtype)
    qpow = q.unsqueeze(1)**ks.unsqueeze(0)
    terms = 1.0 - (1.0-q).unsqueeze(1)*qpow*theta.unsqueeze(1)*y.unsqueeze(1)
    return torch.sum(torch.log(torch.clamp(terms, min=1e-12)), dim=1)

class GaLqNet(nn.Module):
    def __init__(self, in_dim, M, hidden=64):
        super().__init__()
        self.M = float(M)
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU())
        self.hq, self.hr, self.hb = (nn.Linear(hidden,1) for _ in range(3))
    def forward(self, x):
        h = self.body(x)
        q = Q_EPS + (1.0-2.0*Q_EPS)*torch.sigmoid(self.hq(h).squeeze(-1))
        rho = self.M + torch.nn.functional.softplus(self.hr(h).squeeze(-1))
        theta = 1.0/((1.0-q)*rho)
        beta = theta/(1.0+theta) + 0.02 + torch.nn.functional.softplus(self.hb(h).squeeze(-1))
        a = beta*(1.0+theta) - theta
        mean = ((1.0+q)*a + theta)/(beta*(1.0+theta)*theta)
        return {"q":q, "rho":rho, "theta":theta, "beta":beta, "a":a, "mean":mean}
    def nll(self, y, p):
        viol = torch.relu(y - p["rho"] + 1e-6)
        pen = 200.0*torch.mean(viol**2)
        ys = torch.minimum(y, p["rho"]*(1.0-1e-6))
        lin = torch.clamp(p["a"]*ys + 1.0, min=1e-12)
        logc = 2.0*torch.log(p["theta"]) - torch.log(p["beta"]) - torch.log(1.0+p["theta"])
        logf = logc + torch.log(lin) + torch_log_Eq(ys, p["theta"], p["q"])
        return -torch.mean(logf) + pen

# ============================================================
# Deep distributional baselines (shared backbone style)
# ============================================================
class Backbone(nn.Module):
    def __init__(self, in_dim, n_out, hidden=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU())
        self.head = nn.Linear(hidden, n_out)
    def forward(self, x): return self.head(self.body(x))

SP = torch.nn.functional.softplus
EPSP = 1e-4

class GammaNet(nn.Module):
    def __init__(self, in_dim, hidden=64): super().__init__(); self.net = Backbone(in_dim,2,hidden)
    def params(self, x):
        o = self.net(x); k = SP(o[:,0])+EPSP; rate = SP(o[:,1])+EPSP; return k, rate
    def nll(self, y, x):
        k, rate = self.params(x); return -torch.distributions.Gamma(k, rate).log_prob(y).mean()
    def numpy_pred(self, x):
        k, rate = self.params(x); k=k.detach().numpy(); rate=rate.detach().numpy()
        mean = k/rate
        q05 = stats.gamma.ppf(0.05, a=k, scale=1.0/rate)
        q95 = stats.gamma.ppf(0.95, a=k, scale=1.0/rate)
        samp = stats.gamma.rvs(a=k[:,None], scale=1.0/rate[:,None], size=(len(k),S_CRPS), random_state=SEED)
        return mean, q05, q95, samp

class WeibullNet(nn.Module):
    def __init__(self, in_dim, hidden=64): super().__init__(); self.net = Backbone(in_dim,2,hidden)
    def params(self, x):
        o = self.net(x); scale = SP(o[:,0])+EPSP; conc = SP(o[:,1])+EPSP; return scale, conc
    def nll(self, y, x):
        scale, conc = self.params(x); return -torch.distributions.Weibull(scale, conc).log_prob(y).mean()
    def numpy_pred(self, x):
        scale, conc = self.params(x); scale=scale.detach().numpy(); conc=conc.detach().numpy()
        mean = scale*np.exp(np.array([math.lgamma(1.0+1.0/c) for c in conc]))
        q05 = scale*(-np.log(1-0.05))**(1.0/conc)
        q95 = scale*(-np.log(1-0.95))**(1.0/conc)
        samp = stats.weibull_min.rvs(c=conc[:,None], scale=scale[:,None], size=(len(conc),S_CRPS), random_state=SEED)
        return mean, q05, q95, samp

class LogNormalNet(nn.Module):
    def __init__(self, in_dim, hidden=64): super().__init__(); self.net = Backbone(in_dim,2,hidden)
    def params(self, x):
        o = self.net(x); mu = o[:,0]; sig = SP(o[:,1])+EPSP; return mu, sig
    def nll(self, y, x):
        mu, sig = self.params(x); return -torch.distributions.LogNormal(mu, sig).log_prob(y).mean()
    def numpy_pred(self, x):
        mu, sig = self.params(x); mu=mu.detach().numpy(); sig=sig.detach().numpy()
        mean = np.exp(mu+0.5*sig**2)
        q05 = np.exp(mu+sig*stats.norm.ppf(0.05))
        q95 = np.exp(mu+sig*stats.norm.ppf(0.95))
        samp = np.exp(mu[:,None] + sig[:,None]*np.random.RandomState(SEED).randn(len(mu),S_CRPS))
        return mean, q05, q95, samp

class GenGammaNet(nn.Module):
    """Stacy generalized gamma: f(x)= (p/a^d) x^{d-1} exp(-(x/a)^p)/Gamma(d/p)."""
    def __init__(self, in_dim, hidden=64): super().__init__(); self.net = Backbone(in_dim,3,hidden)
    def params(self, x):
        o = self.net(x); a = SP(o[:,0])+EPSP; d = SP(o[:,1])+EPSP; p = SP(o[:,2])+0.2; return a, d, p
    def nll(self, y, x):
        a, d, p = self.params(x); ys = torch.clamp(y, min=1e-8)
        logf = (torch.log(p) - d*torch.log(a) + (d-1.0)*torch.log(ys)
                - (ys/a)**p - torch.lgamma(d/p))
        return -logf.mean()
    def numpy_pred(self, x):
        a, d, p = self.params(x); a=a.detach().numpy(); d=d.detach().numpy(); p=p.detach().numpy()
        # scipy gengamma(a=d/p shape, c=p); scale = a
        sh = d/p
        mean = a*np.exp(np.array([math.lgamma((dd+1.0)/pp)-math.lgamma(dd/pp) for dd,pp in zip(d,p)]))
        q05 = stats.gengamma.ppf(0.05, a=sh, c=p, scale=a)
        q95 = stats.gengamma.ppf(0.95, a=sh, c=p, scale=a)
        samp = stats.gengamma.rvs(a=sh[:,None], c=p[:,None], scale=a[:,None], size=(len(a),S_CRPS), random_state=SEED)
        return mean, q05, q95, samp

S_CRPS = 500

def crps_sample(y, samp):
    """Energy-form CRPS estimator from samples. y: (n,), samp: (n,S)."""
    n, S = samp.shape
    term1 = np.mean(np.abs(samp - y[:,None]), axis=1)
    # E|X-X'| via sorted formula (unbiased): mean over pairs
    ss = np.sort(samp, axis=1)
    w = (2*np.arange(1,S+1)-S-1)
    term2 = np.sum(w*ss, axis=1)/(S*S)
    return np.mean(term1 - 0.5*term2)

# ============================================================
# Generic training / evaluation for baselines
# ============================================================
def train_baseline(model, Xtr, ytr, Xva, yva, epochs=400, lr=3e-3):
    opt = optim.Adam(model.parameters(), lr=lr)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32); ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32); yva_t = torch.tensor(yva, dtype=torch.float32)
    best = float("inf"); best_state = None
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        loss = model.nll(ytr_t, Xtr_t)
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        model.eval()
        with torch.no_grad(): vl = float(model.nll(yva_t, Xva_t))
        if vl < best: best = vl; best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
    if best_state: model.load_state_dict(best_state)
    return model

def eval_baseline(model, Xte, yte):
    Xte_t = torch.tensor(Xte, dtype=torch.float32); yte_t = torch.tensor(yte, dtype=torch.float32)
    model.eval()
    with torch.no_grad(): nll = float(model.nll(yte_t, Xte_t))
    mean, q05, q95, samp = model.numpy_pred(Xte_t)
    rmse = float(np.sqrt(np.mean((mean - yte)**2)))
    cov = float(np.mean((yte >= q05) & (yte <= q95)))
    width = float(np.mean(q95 - q05))
    crps = float(crps_sample(yte, samp))
    return {"NLL":nll, "RMSE":rmse, "CRPS":crps, "Coverage90":cov, "Width90":width}

def train_galq(model, Xtr, ytr, Xva, yva, epochs=400, lr=3e-3):
    opt = optim.Adam(model.parameters(), lr=lr)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32); ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32); yva_t = torch.tensor(yva, dtype=torch.float32)
    best = float("inf"); best_state = None
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        loss = model.nll(ytr_t, model(Xtr_t))
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        model.eval()
        with torch.no_grad(): vl = float(model.nll(yva_t, model(Xva_t)))
        if vl < best: best = vl; best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
    if best_state: model.load_state_dict(best_state)
    return model

def eval_galq(model, Xte, yte):
    Xte_t = torch.tensor(Xte, dtype=torch.float32); yte_t = torch.tensor(yte, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        p = model(Xte_t); nll = float(model.nll(yte_t, p))
        q = p["q"].numpy(); th = p["theta"].numpy(); be = p["beta"].numpy(); mean = p["mean"].numpy()
    q05 = np.array([galq_quantile(th[i], be[i], q[i], 0.05) for i in range(len(q))])
    q95 = np.array([galq_quantile(th[i], be[i], q[i], 0.95) for i in range(len(q))])
    samp = np.array([galq_sample(th[i], be[i], q[i], S_CRPS) for i in range(len(q))])
    rmse = float(np.sqrt(np.mean((mean - yte)**2)))
    cov = float(np.mean((yte >= q05) & (yte <= q95)))
    width = float(np.mean(q95 - q05))
    crps = float(crps_sample(yte, samp))
    return {"NLL":nll, "RMSE":rmse, "CRPS":crps, "Coverage90":cov, "Width90":width}, (mean,q05,q95)

# ============================================================
# Synthetic ground truth (mirrors code.txt)
# ============================================================
def sigmoid(x): return 1.0/(1.0+np.exp(-x))
def q_true(x): return 0.78 + 0.17*sigmoid(2.5*x)
def rho_true(x): return 4.5 + np.exp(0.7*np.sin(np.pi*x))
def theta_true(x): return 1.0/((1.0-q_true(x))*rho_true(x))
def beta_true(x):
    th = theta_true(x); return th/(1.0+th) + 0.35 + 0.10*(x+0.5)**2

def gen_synthetic(n=2600):
    x = np.random.uniform(-1,1,size=n); q=q_true(x); rho=rho_true(x)
    th=1.0/((1.0-q)*rho); be=beta_true(x)
    y = np.array([galq_sample(th[i],be[i],q[i],1, K=choose_K(q[i]))[0] for i in range(n)])
    return x, y

# ============================================================
# (A) Synthetic baseline comparison
# ============================================================
def run_synthetic_comparison():
    print("\n=== (A) Synthetic baseline comparison ===")
    x, y = gen_synthetic(2600)
    X = x[:,None].astype(np.float32); y = y.astype(np.float32)
    Xtr,Xtmp,ytr,ytmp = train_test_split(X,y,test_size=0.25,random_state=SEED)
    Xva,Xte,yva,yte = train_test_split(Xtmp,ytmp,test_size=0.5,random_state=SEED)
    M = RHO_MARGIN*float(y.max())
    rows = {}
    torch.manual_seed(SEED); np.random.seed(SEED)
    galq = train_galq(GaLqNet(1, M), Xtr,ytr,Xva,yva)
    rows["GaL$_q$ (proposed)"], _ = eval_galq(galq, Xte, yte)
    for name, cls in [("Gamma",GammaNet),("Weibull",WeibullNet),("Log-normal",LogNormalNet),("Gen. gamma",GenGammaNet)]:
        torch.manual_seed(SEED); np.random.seed(SEED)
        m = train_baseline(cls(1), Xtr,ytr,Xva,yva)
        rows[name] = eval_baseline(m, Xte, yte)
    df = pd.DataFrame(rows).T[["NLL","RMSE","CRPS","Coverage90","Width90"]]
    df.to_csv(OUT/"table_synth_comparison.csv")
    print(df.round(4))
    return df

# ============================================================
# (B) Real-data application: diabetes
# ============================================================
def run_realdata():
    print("\n=== (B) Real-data application: diabetes ===")
    data = load_diabetes()
    X = data.data.astype(np.float32); y = data.target.astype(np.float32)/100.0  # positive, ~[0.25,3.46]
    Xtr,Xtmp,ytr,ytmp = train_test_split(X,y,test_size=0.30,random_state=SEED)
    Xva,Xte,yva,yte = train_test_split(Xtmp,ytmp,test_size=0.5,random_state=SEED)
    sc = StandardScaler().fit(Xtr)
    Xtr=sc.transform(Xtr).astype(np.float32); Xva=sc.transform(Xva).astype(np.float32); Xte=sc.transform(Xte).astype(np.float32)
    in_dim = X.shape[1]; M = RHO_MARGIN*float(ytr.max())
    print(f"n_train={len(ytr)}, n_val={len(yva)}, n_test={len(yte)}, d={in_dim}, M={M:.3f}, y_range=[{y.min():.3f},{y.max():.3f}]")
    rows = {}
    torch.manual_seed(SEED); np.random.seed(SEED)
    galq = train_galq(GaLqNet(in_dim, M), Xtr,ytr,Xva,yva, epochs=500, lr=2e-3)
    rows["GaL$_q$ (proposed)"], galq_pred = eval_galq(galq, Xte, yte)
    base_pred = {}
    for name, cls in [("Gamma",GammaNet),("Weibull",WeibullNet),("Log-normal",LogNormalNet),("Gen. gamma",GenGammaNet)]:
        torch.manual_seed(SEED); np.random.seed(SEED)
        m = train_baseline(cls(in_dim), Xtr,ytr,Xva,yva, epochs=500, lr=2e-3)
        rows[name] = eval_baseline(m, Xte, yte)
        Xte_t = torch.tensor(Xte, dtype=torch.float32)
        mean,q05,q95,_ = m.numpy_pred(Xte_t); base_pred[name]=(mean,q05,q95)
    df = pd.DataFrame(rows).T[["NLL","RMSE","CRPS","Coverage90","Width90"]]
    df.to_csv(OUT/"table_realdata_comparison.csv")
    print(df.round(4))

    # figure: sorted test predictions with 90% interval (GaL_q)
    mean,q05,q95 = galq_pred
    order = np.argsort(mean); idx = np.arange(len(yte))
    fig, ax = plt.subplots(figsize=(9,5))
    ax.fill_between(idx, q05[order], q95[order], alpha=0.25, color="tab:blue", label=r"GaL$_q$ 90% interval")
    ax.plot(idx, mean[order], color="tab:blue", lw=2, label=r"GaL$_q$ predicted mean")
    ax.scatter(idx, yte[order], s=18, color="black", alpha=0.6, label="Observed (test)")
    ax.set_xlabel("Test sample (sorted by predicted mean)")
    ax.set_ylabel("Disease progression / 100")
    ax.set_title("Real-data predictive intervals (diabetes)")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT/"fig_realdata_intervals.png"); plt.close(fig)

    # figure: CRPS / NLL bar comparison
    fig, axes = plt.subplots(1,2, figsize=(11,4.2))
    names = list(df.index)
    axes[0].bar(names, df["NLL"].values, color=["tab:blue"]+["tab:gray"]*4)
    axes[0].set_title("Test NLL (lower is better)"); axes[0].tick_params(axis="x", rotation=30)
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[1].bar(names, df["CRPS"].values, color=["tab:blue"]+["tab:gray"]*4)
    axes[1].set_title("Test CRPS (lower is better)"); axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT/"fig_realdata_scores.png"); plt.close(fig)
    return df

# ============================================================
# (C) Conditional density vs covariate (visualisation only)
# ============================================================
def plot_conditional_density_vs_x():
    print("\n=== (C) Conditional density vs covariate ===")
    xs = [-0.8,-0.4,0.0,0.4,0.8]
    fig, ax = plt.subplots(figsize=(8.5,5.2))
    for x in xs:
        q=float(q_true(x)); rho=float(rho_true(x)); th=theta_true(x); be=beta_true(x)
        yy = np.linspace(0, support_endpoint(th,q)*0.999, 500)
        ff = np.array([galq_density(v, th, be, q) for v in yy])
        ax.plot(yy, ff, label=fr"$x={x:+.1f}$ ($q={q:.2f},\ \rho={rho:.2f}$)")
    ax.set_xlabel(r"$y$"); ax.set_ylabel(r"$f(y\mid x)$")
    ax.set_title(r"Conditional Modified Gamma--Lindley $q$ density across covariate values")
    ax.set_xlim(0, 12); ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT/"fig_conditional_density_vs_x.png"); plt.close(fig)

if __name__ == "__main__":
    df_synth = run_synthetic_comparison()
    df_real = run_realdata()
    plot_conditional_density_vs_x()
    summary = {"synthetic": df_synth.round(6).to_dict(orient="index"),
               "realdata": df_real.round(6).to_dict(orient="index")}
    with open(OUT/"revision_metrics.json","w") as f: json.dump(summary, f, indent=2)
    print("\nAll revision experiment outputs saved to:", OUT)
