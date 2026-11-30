"""Predictors P01-P11 for the hold-input counterfactual forecasting task (physical prediction benchmark).

Common interface:
    fit(train, val, budget)            -> None   (records train_seconds, n_params)
    predict(ws) -> (mu, sigma)         -> (Nw, H, n_obs) mean, and a per-point scale
                                          (None = constant scale) used by the common
                                          split-conformal layer (conformal.py).
Information access: observable columns + nominal parameters + known metadata (noise std,
thresholds, nominal disturbance schedules). P11 is an ORACLE (true state, true params).
Equal-budget rule for neural models: same number of gradient steps, batch size, optimizer
and validation-based checkpoint selection (budget dict).
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from physical_world_simulator.datasets import SYSTEMS

from .data import (DT, WindowSet, initial_state, nominal_params, params_learnable, rollout, run_observer,
                   uncertain_params)
from .models import MODELS, param_tensors

torch.set_default_dtype(torch.float64)


def _scales(system):
    m = MODELS[system]
    sc = torch.tensor([m.scale[v] for v in m.observed], dtype=DT)
    off = torch.tensor([m.offset[v] for v in m.observed], dtype=DT)
    return sc, off


def _masked_mse(pred, target):
    m = ~torch.isnan(target)
    diff = torch.where(m, pred - torch.nan_to_num(target), torch.zeros_like(pred))
    return (diff ** 2).sum() / m.sum().clamp(min=1)


def _features(ws: WindowSet):
    sc, off = _scales(ws.system)
    yh = (ws.y_hist - ws.y_last[:, None]) / sc
    tod = 2 * np.pi * (ws.t0 / 86400.0)
    static = torch.cat([(ws.y_last - off) / sc, ws.u0, torch.sin(tod)[:, None], torch.cos(tod)[:, None]], 1)
    seq = torch.cat([yh, ws.m_hist, ws.u_hist], 2)
    return seq, static


def _target(ws):
    sc, _ = _scales(ws.system)
    return (ws.ycf - ws.y_last[:, None]) / sc


def _untarget(ws, z):
    sc, _ = _scales(ws.system)
    return ws.y_last[:, None] + z * sc


class Predictor:
    code = "P00"
    name = "base"
    oracle = False
    uses_physics = False

    def __init__(self):
        self.train_seconds = 0.0
        self.n_params = 0

    def fit(self, train, val, budget):
        pass

    def predict(self, ws):
        raise NotImplementedError


# ---------------------------------------------------------------- P01 / P02 -------------------
class Persistence(Predictor):
    code, name = "P01", "persistence"

    def predict(self, ws):
        H = ws.ycf.shape[1]
        return ws.y_last[:, None].expand(-1, H, -1).clone(), None


class Ridge(Predictor):
    code, name = "P02", "linear_ridge"

    def __init__(self, alpha=1e-2):
        super().__init__()
        self.alpha = alpha

    def _X(self, ws):
        seq, static = _features(ws)
        X = torch.cat([seq.flatten(1), static, torch.ones(len(static), 1)], 1)
        return X

    def fit(self, train, val, budget):
        t = time.time()
        X, Y = self._X(train), _target(train).flatten(1)
        self.W = torch.zeros(X.shape[1], Y.shape[1])
        I = torch.eye(X.shape[1]) * self.alpha * len(X)
        for j in range(Y.shape[1]):
            m = ~torch.isnan(Y[:, j])
            Xm = X[m]
            self.W[:, j] = torch.linalg.solve(Xm.T @ Xm + I, Xm.T @ Y[m, j])
        self.n_params = self.W.numel()
        self.train_seconds = time.time() - t

    def predict(self, ws):
        z = (self._X(ws) @ self.W).reshape(ws.ycf.shape)
        return _untarget(ws, z), None


# ---------------------------------------------------------------- neural helpers ------------
def _train_loop(model, loss_fn, n, val_fn, budget, params=None, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(params if params is not None else model.parameters(), lr=budget.get("lr", 1e-3))
    best, best_state = float("inf"), None
    g = torch.Generator().manual_seed(seed)
    steps, bs = budget["steps"], budget["batch"]
    for s in range(1, steps + 1):
        idx = torch.randint(0, n, (min(bs, n),), generator=g)
        opt.zero_grad()
        loss = loss_fn(idx)
        loss.backward()
        opt.step()
        if s % budget.get("val_every", 250) == 0 or s == steps:
            with torch.no_grad():
                v = float(val_fn())
            if v < best:
                best = v
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best


class MLPNet(nn.Module):
    def __init__(self, d_in, d_out, width=128, depth=3):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MLP(Predictor):
    code, name = "P03", "mlp"

    def fit(self, train, val, budget):
        t = time.time()
        seq, st = _features(train)
        X = torch.cat([seq.flatten(1), st], 1)
        Y = _target(train).flatten(1)
        vs, vst = _features(val)
        Xv, Yv = torch.cat([vs.flatten(1), vst], 1), _target(val).flatten(1)
        self.net = MLPNet(X.shape[1], Y.shape[1], budget["width"], budget["depth"])
        _train_loop(self.net, lambda i: _masked_mse(self.net(X[i]), Y[i]), len(X),
                    lambda: _masked_mse(self.net(Xv), Yv), budget, seed=budget.get("seed", 0))
        self.n_params = sum(p.numel() for p in self.net.parameters())
        self.train_seconds = time.time() - t

    def predict(self, ws):
        seq, st = _features(ws)
        with torch.no_grad():
            z = self.net(torch.cat([seq.flatten(1), st], 1)).reshape(ws.ycf.shape)
        return _untarget(ws, z), None


class GRUNet(nn.Module):
    def __init__(self, d_seq, d_static, d_out, width=64):
        super().__init__()
        self.gru = nn.GRU(d_seq, width, batch_first=True)
        self.head = MLPNet(width + d_static, d_out, width=128, depth=2)

    def forward(self, seq, st):
        _, h = self.gru(seq)
        return self.head(torch.cat([h[-1], st], 1))


class GRU(Predictor):
    code, name = "P04", "gru"

    def fit(self, train, val, budget):
        t = time.time()
        seq, st = _features(train)
        Y = _target(train).flatten(1)
        vs, vst = _features(val)
        Yv = _target(val).flatten(1)
        self.net = GRUNet(seq.shape[2], st.shape[1], Y.shape[1], budget.get("gru_width", 64))
        _train_loop(self.net, lambda i: _masked_mse(self.net(seq[i], st[i]), Y[i]), len(Y),
                    lambda: _masked_mse(self.net(vs, vst), Yv), budget, seed=budget.get("seed", 0))
        self.n_params = sum(p.numel() for p in self.net.parameters())
        self.train_seconds = time.time() - t

    def predict(self, ws):
        seq, st = _features(ws)
        with torch.no_grad():
            z = self.net(seq, st).reshape(ws.ycf.shape)
        return _untarget(ws, z), None


# ---------------------------------------------------------------- physics-based --------------
class NominalODE(Predictor):
    code, name = "P05", "nominal_ode"
    uses_physics = True

    def params(self, system):
        return param_tensors(nominal_params(system))

    def predict(self, ws):
        p = self.params(ws.system)
        with torch.no_grad():
            x0 = run_observer(ws, p)
            mu = rollout(ws.system, x0, ws.u0, ws.t0, p, ws.ycf.shape[1])
        return mu, None


class CalibratedODE(NominalODE):
    """Least-squares (Adam through the differentiable rollout) calibration of the uncertain
    parameters' log-multipliers on TRAINING windows; 2 observer/calibration alternations.
    In regimes A and C there is nothing to calibrate (true = nominal): identical to P05."""
    code, name = "P06", "calibrated_ode"

    def fit(self, train, val, budget):
        t = time.time()
        self.system = train.system
        self.log_mult = {k: torch.zeros((), requires_grad=True) for k in uncertain_params(train.system)}
        if params_learnable(train.regime):
            sc, _ = _scales(train.system)
            opt = torch.optim.Adam(list(self.log_mult.values()), lr=budget.get("calib_lr", 2e-2))
            g = torch.Generator().manual_seed(0)
            for outer in range(2):
                with torch.no_grad():
                    x0 = run_observer(train, self.params(train.system))
                for s in range(budget["calib_steps"]):
                    idx = torch.randint(0, len(x0), (min(256, len(x0)),), generator=g)
                    opt.zero_grad()
                    p = self.params(train.system)
                    mu = rollout(train.system, x0[idx], train.u0[idx], train.t0[idx], p, train.ycf.shape[1])
                    loss = _masked_mse(mu / sc, train.ycf[idx] / sc) + 1e-3 * sum(v ** 2 for v in self.log_mult.values())
                    loss.backward()
                    opt.step()
                    with torch.no_grad():
                        for v in self.log_mult.values():
                            v.clamp_(-0.7, 0.7)
        self.n_params = len(self.log_mult)
        self.train_seconds = time.time() - t

    def params(self, system):
        lm = getattr(self, "log_mult", None)
        return param_tensors(nominal_params(system), lm)

    def multipliers(self):
        return {k: float(torch.exp(v)) for k, v in self.log_mult.items()}


DIST_KEY = {"water_tank": ("q_d", 0.003), "dc_motor": ("tau_L", 0.2), "hvac": ("Q_sol", 2000.0),
            "thermal_process": ("Q_d", 1.0e4)}


class EKF(Predictor):
    """Augmented extended Kalman filter (nominal parameters): model state + one additive input-
    disturbance state (random walk) on the main balance equation (offset-free estimation).
    Linearised covariance propagation over the horizon (disturbance held constant).
    Jacobians by batched forward finite differences. Process-noise level chosen on validation
    from a fixed 3-value grid (equal small tuning budget for all tuned baselines).
    Design-log note: the disturbance state was added after the smoke run showed that unmeasured
    inflow/heat disturbances dominate errors of all physics models (the corresponding study record)."""
    code, name = "P07", "ekf_augmented"
    uses_physics = True

    def fit(self, train, val, budget):
        t = time.time()
        best = None
        for q in (1e-3, 1e-2, 1e-1):
            self.q = q
            mu, _ = self.predict(val)
            err = float(_masked_mse(mu, val.ycf))
            if best is None or err < best[0]:
                best = (err, q)
        self.q = best[1]
        self.n_params = 1
        self.train_seconds = time.time() - t

    def _fns(self, system, p):
        model = MODELS[system]
        key, _ = DIST_KEY[system]
        Tr = SYSTEMS[system].Tr
        n = len(model.dyn)

        def step(xa, u, t):
            x, dh = xa[:, :n], xa[:, n]

            def dfn(tt, pp, _dh=dh):
                d = model.d_nom(tt, pp)
                d[key] = d[key] + _dh
                return d
            x1 = model.rk4(x, u, t, Tr, p, n_sub=model.n_sub, d_fn=dfn)
            return torch.cat([x1, dh[:, None]], 1)

        def hf(xa, u, t):
            d = model.d_nom(t, p)
            d[key] = d[key] + xa[:, n]
            o = model.outputs(xa[:, :n], u, d, p)
            return torch.stack([o[v] for v in model.observed], 1)
        return step, hf

    @staticmethod
    def _jac(fn, xa, u, t, scale):
        f0 = fn(xa, u, t)
        cols = []
        for j in range(xa.shape[1]):
            e = 1e-6 * scale[j]
            xp = xa.clone(); xp[:, j] += e
            cols.append((fn(xp, u, t) - f0) / e)
        return torch.stack(cols, 2), f0

    def predict(self, ws):
        system = ws.system
        model = MODELS[system]
        Tr = SYSTEMS[system].Tr
        key, dsc = DIST_KEY[system]
        p = param_tensors(nominal_params(system))
        step, hf = self._fns(system, p)
        sc = torch.tensor([model.scale[s] for s in model.dyn] + [dsc])
        Q = torch.diag((self.q * sc) ** 2)
        Y = torch.as_tensor(np.stack([t["y"] for t in ws.traj_obs]))
        U = torch.as_tensor(np.stack([t["u"] for t in ws.traj_obs]))
        Tm = torch.as_tensor(np.stack([t["t"] for t in ws.traj_obs]))
        Rv = torch.as_tensor(np.stack([t["noise"] for t in ws.traj_obs])) ** 2 + 1e-12
        Yff = torch.as_tensor(np.stack([t["yff"] for t in ws.traj_obs]))
        B, N, n_obs = Y.shape
        n = len(sc)
        x = torch.cat([initial_state(system, Yff[:, 0], U[:, 0], p), torch.zeros(B, 1)], 1)
        P = torch.diag_embed((sc ** 2).expand(B, n).clone())
        xs = torch.empty(B, N, n); Ps = torch.empty(B, N, n, n)
        I = torch.eye(n).expand(B, n, n)
        with torch.no_grad():
            for k in range(N):
                if k > 0:
                    F, x = self._jac(step, x, U[:, k - 1], Tm[:, k - 1], sc)
                    P = F @ P @ F.transpose(1, 2) + Q
                yk = Y[:, k]
                m = ~torch.isnan(yk)
                if m.any():
                    Hm, h0 = self._jac(hf, x, U[:, k], Tm[:, k], sc)
                    Hm = Hm * m[..., None]
                    innov = torch.where(m, torch.nan_to_num(yk) - h0, torch.zeros_like(yk))
                    S = Hm @ P @ Hm.transpose(1, 2) + torch.diag_embed(Rv)
                    K = P @ Hm.transpose(1, 2) @ torch.linalg.inv(S)
                    x = x + (K @ innov[..., None])[..., 0]
                    P = (I - K @ Hm) @ P
                    P = 0.5 * (P + P.transpose(1, 2))
                x = torch.cat([model.project(x[:, :-1]), x[:, -1:]], 1)
                xs[:, k], Ps[:, k] = x, P
            x = xs[ws.win_traj, ws.win_row]
            P = Ps[ws.win_traj, ws.win_row]
            Rw = Rv[ws.win_traj]
            H = ws.ycf.shape[1]
            Iw = torch.eye(n).expand(len(x), n, n)
            mu = torch.empty(len(x), H, n_obs); sd = torch.empty_like(mu)
            t = ws.t0.clone()
            Qf = Q.clone(); Qf[-1, -1] = 0.0          # disturbance held constant over the forecast
            for k in range(H):
                F, x = self._jac(step, x, ws.u0, t, sc)
                P = F @ P @ F.transpose(1, 2) + Qf
                t = t + Tr
                Hm, h0 = self._jac(hf, x, ws.u0, t, sc)
                mu[:, k] = h0
                sd[:, k] = torch.sqrt(torch.diagonal(Hm @ P @ Hm.transpose(1, 2), dim1=1, dim2=2).clamp(min=0) + Rw)
        return mu, sd


class GreyBox(CalibratedODE):
    """Calibrated physical model (re-uses the fitted P06 parameters) + ridge residual correction
    learned on training windows."""
    code, name = "P08", "grey_box"

    def __init__(self, calibrated: CalibratedODE | None = None):
        super().__init__()
        self.calibrated = calibrated

    def fit(self, train, val, budget):
        if self.calibrated is not None:
            self.log_mult = self.calibrated.log_mult
            self.train_seconds, self.n_params = self.calibrated.train_seconds, self.calibrated.n_params
        else:
            super().fit(train, val, budget)
        t = time.time()
        base, _ = CalibratedODE.predict(self, train)
        sc, _ = _scales(train.system)
        X = self._X(train, base)
        Y = ((train.ycf - base) / sc).flatten(1)
        self.W = torch.zeros(X.shape[1], Y.shape[1])
        I = torch.eye(X.shape[1]) * 1e-1 * len(X)
        for j in range(Y.shape[1]):
            m = ~torch.isnan(Y[:, j])
            self.W[:, j] = torch.linalg.solve(X[m].T @ X[m] + I, X[m].T @ Y[m, j])
        self.n_params += self.W.numel()
        self.train_seconds += time.time() - t

    def _X(self, ws, base):
        seq, st = _features(ws)
        sc, off = _scales(ws.system)
        return torch.cat([seq.flatten(1), st, ((base - off) / sc).flatten(1), torch.ones(len(st), 1)], 1)

    def predict(self, ws):
        base, _ = CalibratedODE.predict(self, ws)
        sc, _ = _scales(ws.system)
        corr = (self._X(ws, base) @ self.W).reshape(base.shape) * sc
        return base + corr, None


# ---------------------------------------------------------------- PINN ------------------------
class PINNNet(nn.Module):
    def __init__(self, d_ctx, n_dyn, width, depth):
        super().__init__()
        self.body = MLPNet(d_ctx + 1, n_dyn, width, depth)

    def forward(self, ctx, tau_n):
        return self.body(torch.cat([ctx, tau_n[:, None]], 1))


class PINN(Predictor):
    """Conditional (parametric) PINN for the hold-input flow map:
        x_hat(tau) = x0 + (tau/T_H) * scale * N(ctx, tau/T_H)       (hard initial condition)
    ctx = [normalised observer state x0, held input u0, time-of-day].
    Loss = l_data * masked MSE(outputs(x_hat(tau_k)), y_cf)  +  l_phys * mean ||(dx_hat/dtau - f(x_hat))*T_H/scale||^2
    on random collocation points tau ~ U(0, T_H). Boundary term: not applicable (lumped ODEs).
    Initial term: enforced exactly by construction (lambda_initial = 0 by design).
    Regimes B/D: uncertain parameters' log-multipliers are learned jointly (inverse PINN)."""
    code, name = "P09", "pinn"
    uses_physics = True

    def _ctx(self, ws, x0):
        m = MODELS[ws.system]
        sc = torch.tensor([m.scale[s] for s in m.dyn]); off = torch.tensor([m.offset[s] for s in m.dyn])
        tod = 2 * np.pi * (ws.t0 / 86400.0)
        return torch.cat([(x0 - off) / sc, ws.u0, torch.sin(tod)[:, None], torch.cos(tod)[:, None]], 1), sc

    def _xhat(self, ctx, x0, sc, tau, TH):
        return x0 + (tau / TH)[:, None] * sc * self.net(ctx, tau / TH)

    def fit(self, train, val, budget, seed=0):
        t = time.time()
        torch.manual_seed(seed)
        system = train.system
        model = MODELS[system]
        self.system = system
        Tr, H = SYSTEMS[system].Tr, train.ycf.shape[1]
        TH = Tr * H
        self.log_mult = {k: torch.zeros((), requires_grad=params_learnable(train.regime))
                         for k in uncertain_params(system)}
        p_nom = param_tensors(nominal_params(system))
        with torch.no_grad():
            x0 = run_observer(train, p_nom)
            x0v = run_observer(val, p_nom)
        self.x0_cache = None
        ctx, sc = self._ctx(train, x0)
        sco_dyn = sc
        ctxv, _ = self._ctx(val, x0v)
        self.net = PINNNet(ctx.shape[1], len(model.dyn), budget["width"], budget["depth"])
        sco, _ = _scales(system)
        taus = Tr * torch.arange(1, H + 1, dtype=DT)
        g = torch.Generator().manual_seed(seed)
        lam_d, lam_p, n_col = budget.get("lambda_data", 1.0), budget.get("lambda_physics", 1.0), budget.get("n_colloc", 8)

        def outputs(xh, u, tt, p):
            o = model.outputs(xh, u, model.d_nom(tt, p), p)
            return torch.stack([o[v] for v in model.observed], -1)

        n_dp = budget.get("n_data_points", 8)

        def data_loss(i, c, x0_, ws, full=False):
            """Masked MSE on the counterfactual measurements. Training: an unbiased random subset of
            n_dp horizon points per window; validation: all points."""
            B = len(i)
            if full:
                kk = torch.arange(H).repeat(B)
                wi = torch.arange(B).repeat_interleave(H)
            else:
                kk = torch.randint(0, H, (B * n_dp,), generator=g)
                wi = torch.arange(B).repeat_interleave(n_dp)
            tau = taus[kk]
            ii = i[wi]
            p = param_tensors(nominal_params(system), self.log_mult)
            xh = self._xhat(c[ii], x0_[ii], sco_dyn, tau, TH)
            y = outputs(xh, ws.u0[ii], ws.t0[ii] + tau, p)
            return _masked_mse(y / sco, ws.ycf[ii, kk] / sco)

        def phys_loss(i, g):
            from torch.func import jvp
            B = len(i)
            tau = torch.rand(B * n_col, generator=g) * TH
            rep = lambda a: a[i].repeat_interleave(n_col, 0)
            p = param_tensors(nominal_params(system), self.log_mult)
            c, x0r = rep(ctx), rep(x0)
            # exact time derivative by forward-mode automatic differentiation (one pass)
            xh, dx = jvp(lambda tt: self._xhat(c, x0r, sc, tt, TH), (tau,), (torch.ones_like(tau),))
            f = model.f(xh, rep(train.u0), model.d_nom(rep(train.t0) + tau, p), p)
            return (((dx - f) * TH / sc) ** 2).mean()

        params = list(self.net.parameters()) + [v for v in self.log_mult.values() if v.requires_grad]
        self.curve = []

        def loss_fn(i):
            ld, lp = data_loss(i, ctx, x0, train), phys_loss(i, g)
            self.curve.append((float(ld.detach()), float(lp.detach())))
            reg = 1e-3 * sum(v ** 2 for v in self.log_mult.values())
            return lam_d * ld + lam_p * lp + reg

        _train_loop(self.net, loss_fn, len(x0), lambda: data_loss(torch.arange(len(x0v)), ctxv, x0v, val, full=True),
                    budget, params=params, seed=seed)
        self.n_params = sum(p.numel() for p in self.net.parameters()) + len(self.log_mult)
        self.train_seconds = time.time() - t

    def predict(self, ws):
        model = MODELS[ws.system]
        Tr, H = SYSTEMS[ws.system].Tr, ws.ycf.shape[1]
        TH = Tr * H
        with torch.no_grad():
            p = param_tensors(nominal_params(ws.system), self.log_mult)
            x0 = run_observer(ws, param_tensors(nominal_params(ws.system)))
            ctx, sc = self._ctx(ws, x0)
            B = len(x0)
            tau = (Tr * torch.arange(1, H + 1, dtype=DT)).repeat(B)
            rep = lambda a: a.repeat_interleave(H, 0)
            xh = self._xhat(rep(ctx), rep(x0), sc, tau, TH)
            o = model.outputs(xh, rep(ws.u0), model.d_nom(rep(ws.t0) + tau, p), p)
            y = torch.stack([o[v] for v in model.observed], -1).reshape(B, H, -1)
        return y, None

    def residual(self, ws, n=4):
        """Mean squared normalised physics residual on ws (diagnostic, NOT an uncertainty)."""
        model = MODELS[ws.system]
        Tr, H = SYSTEMS[ws.system].Tr, ws.ycf.shape[1]
        TH = Tr * H
        p = param_tensors(nominal_params(ws.system), self.log_mult)
        x0 = run_observer(ws, param_tensors(nominal_params(ws.system))).detach()
        ctx, sc = self._ctx(ws, x0)
        from torch.func import jvp
        tau = torch.rand(len(x0) * n) * TH
        rep = lambda a: a.repeat_interleave(n, 0)
        with torch.no_grad():
            xh, dx = jvp(lambda tt: self._xhat(rep(ctx), rep(x0), sc, tt, TH), (tau,), (torch.ones_like(tau),))
            f = model.f(xh, rep(ws.u0), model.d_nom(rep(ws.t0) + tau, p), p)
        return float((((dx - f) * TH / sc) ** 2).mean())


class EnsemblePINN(Predictor):
    """Deep ensemble of M independently initialised PINNs; sigma = ensemble std (then calibrated by
    normalised split-conformal). Training cost = M x PINN budget (reported)."""
    code, name = "P10", "ensemble_pinn"
    uses_physics = True

    def __init__(self, members=5, base=None):
        super().__init__()
        self.M = members
        self.base = base

    def fit(self, train, val, budget):
        t = time.time()
        self.members = []
        if self.base is not None:   # reuse P09 as member 0 (same budget, seed 0)
            self.members.append(self.base)
        for s in range(len(self.members), self.M):
            m = PINN()
            m.fit(train, val, budget, seed=1000 + s)
            self.members.append(m)
        self.n_params = sum(m.n_params for m in self.members)
        self.train_seconds = sum(m.train_seconds for m in self.members)

    def predict(self, ws):
        preds = torch.stack([m.predict(ws)[0] for m in self.members])
        sc, _ = _scales(ws.system)
        return preds.mean(0), preds.std(0) + 1e-3 * sc


# ---------------------------------------------------------------- P11 oracle -------------------
class Oracle(Predictor):
    """ORACLE reference (privileged information): TRUE state at t0 and TRUE (possibly drifted)
    parameters, but NOMINAL disturbance model and the same reduced motor model. It is therefore
    NOT an upper bound on achievable accuracy (physical prediction benchmark: data-driven P03/P04 beat it, because
    unmeasured disturbances / unmodelled dynamics dominate). Never a deployable predictor."""
    code, name = "P11", "oracle_true_state_params"
    oracle = True
    uses_physics = True

    def predict(self, ws):
        assert ws.hidden is not None, "oracle requires the explicitly-flagged hidden path"
        system = ws.system
        model = MODELS[system]
        x0 = torch.tensor([[h[f"x_{s}"] for s in model.dyn] for h in ws.hidden["x0"]])
        bv = {k[2:]: torch.tensor([h[k] for h in ws.hidden["p0"]]) for k in ws.hidden["p0"][0]}
        p = param_tensors(nominal_params(system), batch_values=bv)
        with torch.no_grad():
            mu = rollout(system, x0, ws.u0, ws.t0, p, ws.ycf.shape[1])
        return mu, None


ALL = [Persistence, Ridge, MLP, GRU, NominalODE, CalibratedODE, EKF, GreyBox, PINN, EnsemblePINN, Oracle]
