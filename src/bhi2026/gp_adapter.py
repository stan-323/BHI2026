from __future__ import annotations

from dataclasses import replace as _dc_replace

import numpy as np

from bhi2026.harness.scenarios import node_type
from bhi2026.harness.sim import solve_slot_lp
from bhi2026.observation_gp import stress_posterior


def _depth_for_node(node, num_critical) -> int:
    kind = node_type(node, num_critical)
    return 10 if kind == "implant10" else (30 if kind == "implant30" else 0)


class GPController:
    """同一 GP 驱动的一对 matched 钩子：
      - label_estimator(决策)：每个植入节点合成 hub 观测 → GP inverse argmax 标签；
        同时按 GP 决策不确定性 (1-confidence) 计算关键节点的安全裕度膨胀量并缓存。
      - safety_boost(预留)：读缓存，给关键节点抬高 E_tar/safe_floor（前瞻性预留能量缓冲）。
    point=True → boost 恒 0（点估计基线：同样的[可能错的]决策，但不额外预留）。
    const_boost not None → confidence-blind 常数预留基线：关键节点恒抬高 const_boost
        （决策仍走 GP inverse，与 confidence-driven 臂逐时隙同决策；只有预留策略不同）。
        用于"是否需要 GP 置信度 c_i"的反事实对照：同总预算下 confidence-driven 把预留
        集中在不确定时刻，常数预留则均匀摊开。两者只差预留的*瞄准*，不差*总量*。
    两钩子靠 (seed,t) 缓存桥接（run_method 中 label_estimator 必在 solve_slot_lp 之前同一时隙调用）。
    kappa = 鲁棒强度（能量单位，最大额外预留 = kappa）。
    """

    def __init__(self, gp, freq, obs_noise_db, kappa, *, point=False, const_boost=None,
                 noise_schedule=None, seed_offset=11000, boost_scale=1.0, audit=False,
                 conservative_rx=False, rx_alpha=0.05):
        self.gp = gp
        self.freq = freq
        self.obs_noise_db = obs_noise_db
        self.kappa = kappa
        self.point = point
        self.const_boost = const_boost
        # noise_schedule(t)->sigma_o(t)：时变/异质观测质量（如 stress 窗内读数更脏）。
        # None → 全程恒定 obs_noise_db（向后兼容）。hub 已知当前信道 SNR，故似然也用 sigma_o(t)，
        # 这正是 confidence-weighting 能发挥作用的前提：clean 时隙 c 高→预留~0，noisy 时隙 c 低→预留高。
        self.noise_schedule = noise_schedule
        self.seed_offset = seed_offset
        # boost_scale: paper units — b_i = kappa*(1-c_i)*boost_scale, with
        # boost_scale=(E_max−E_min) matching the paper's reserve-boost equation.
        # Default 1.0 keeps the legacy energy-unit kappa semantics.
        self.boost_scale = float(boost_scale)
        # conservative_rx: posterior-conservative receiver-cap rows for implant
        # nodes — the LP cap constraint uses the coupling *upper* bound and the
        # admissible-power *lower* bound over the posterior-plausible state set
        # {s: P(s|o) >= rx_alpha} (same bounds as the certificate). Only the cap
        # row is affected; harvest coefficients stay at the MAP state.
        self.conservative_rx = bool(conservative_rx)
        self.rx_alpha = float(rx_alpha)
        self.audit = bool(audit)
        self.audit_records = []  # (seed, t, node, depth, sigma_o, true_stress, decided_stress, p_stress, confidence)
        self._boost = {}   # (seed, t) -> np.ndarray[num_nodes]
        self._conf = {}    # (seed, t) -> np.ndarray[num_nodes] (nan for surface)
        self._pstress = {} # (seed, t) -> np.ndarray[num_nodes] (nan for surface)
        self._lib = None   # decision library cached by label_estimator (for rx_transform)
        self._is_critical = None   # 缓存关键掩码，供 mean_critical_boost() 计算 matched 预算

    def _noise_at(self, t) -> float:
        if self.noise_schedule is not None:
            return float(self.noise_schedule(int(t)))
        return float(self.obs_noise_db)

    def label_estimator(self, t, true_labels, trace, library):
        self._lib = library
        nc = int(trace.is_critical.sum())
        decisions = []
        boost = np.zeros(len(true_labels), dtype=float)
        conf = np.full(len(true_labels), np.nan)
        pstress = np.full(len(true_labels), np.nan)
        for node, label in enumerate(true_labels):
            depth = _depth_for_node(node, nc)
            if depth == 0:                       # surface：维持真标签，不预留
                decisions.append(label)
                continue
            true_stress = 1 if label.endswith("_stress") else 0
            obs_mean, _ = self.gp.predict(
                np.array([depth / 30.0, float(true_stress), 0, 0, 0, self.freq / 40.0])
            )
            sig = self._noise_at(t)
            rng = np.random.default_rng(self.seed_offset + int(trace.seed) * 1_000_003 + t * 1009 + node * 37)
            obs_db = obs_mean + float(rng.normal(0.0, sig))
            post = stress_posterior(self.gp.predict, obs_db, sig, depth, self.freq)
            decided = 1 if post["P_barrier"] >= 0.5 else 0
            decisions.append(f"implant{depth}_{'stress' if decided else 'rest'}")
            conf[node] = post["confidence"]
            pstress[node] = post["P_barrier"]
            if self.audit:
                self.audit_records.append((int(trace.seed), int(t), int(node), int(depth),
                                           float(sig), int(true_stress), int(decided),
                                           float(post["P_barrier"]), float(post["confidence"])))
            if (not self.point) and trace.is_critical[node]:
                if self.const_boost is not None:
                    # confidence-blind 常数预留（对照臂）：同决策、恒定预留
                    boost[node] = float(self.const_boost)
                else:
                    # 决策越不确定（confidence 越低）→ 预留越多；确定时退化为 0（=point）
                    boost[node] = self.kappa * (1.0 - post["confidence"]) * self.boost_scale
        self._is_critical = np.asarray(trace.is_critical, dtype=bool)
        key = (int(trace.seed), int(t))
        self._boost[key] = boost
        self._conf[key] = conf
        self._pstress[key] = pstress
        return decisions

    def confidence_at(self, seed, t):
        return self._conf.get((int(seed), int(t)))

    def pstress_at(self, seed, t):
        return self._pstress.get((int(seed), int(t)))

    def rx_transform(self, t, coeff, labels, trace):
        """decision_coeff_transform hook: posterior-robust receiver-cap rows.
        The MAP-state cap row  g(s_hat) P_H u <= P_cap(s_hat)  only protects the
        receiver if the MAP state is correct. Instead we enforce the cap for
        EVERY posterior-plausible state s (P(s|o) >= rx_alpha):
            u <= min_s P_cap(s) / (g(s) P_H),
        encoded as a single row by rescaling the cap right-hand side while
        keeping the MAP coupling on the left. This is the state-coherent version
        of the conservative bounds (each candidate state keeps its own (g, cap)
        pair), so it does not pair a strong coupling with a foreign cap.
        Requires label_estimator to have run for this (seed, t) already, which
        run_method guarantees. No-op unless conservative_rx is set."""
        if not self.conservative_rx:
            return coeff
        ps = self._pstress.get((int(trace.seed), int(t)))
        if ps is None:
            return coeff
        lib = self._lib
        if lib is None:
            return coeff
        nc = int(trace.is_critical.sum())
        g = np.asarray(coeff.g, dtype=float)
        p_cap = np.asarray(coeff.p_rx_cap, dtype=float).copy()
        for node in range(len(labels)):
            depth = _depth_for_node(node, nc)
            if depth == 0 or np.isnan(ps[node]):
                continue
            p1 = float(ps[node])
            if p1 >= 1.0 - self.rx_alpha:
                plausible = [f"implant{depth}_stress"]
            elif p1 <= self.rx_alpha:
                plausible = [f"implant{depth}_rest"]
            else:
                plausible = [f"implant{depth}_rest", f"implant{depth}_stress"]
            dec_row = lib.coeff(labels[node])
            p_ref = p_cap[node] / max(dec_row.p_rx_cap_norm, 1e-12)
            ratio = min(p_ref * lib.coeff(lbl).p_rx_cap_norm / max(lib.coeff(lbl).g_norm, 1e-12)
                        for lbl in plausible)
            p_cap[node] = g[node] * ratio
        return _dc_replace(coeff, p_rx_cap=p_cap)

    def mean_critical_boost(self) -> float:
        """整段 episode 内关键节点的平均预留量（含确定时刻的 0）。
        confidence-driven 臂跑完后调用 → 得到该 seed 的实际平均预留，
        作为 matched-budget 常数预留对照臂的 const_boost。"""
        if not self._boost or self._is_critical is None or not self._is_critical.any():
            return 0.0
        vals = [arr[self._is_critical] for arr in self._boost.values()]
        return float(np.concatenate(vals).mean())

    def safety_boost(self, t, trace):
        key = (int(trace.seed), int(t))
        if key in self._boost:
            return self._boost[key]
        return np.zeros(len(trace.is_critical), dtype=float)


def feasibility_certificate(cfg, wp, decision_coeff, e, q, rho, critical, safety_boost=None):
    """每时隙鲁棒可行性证书：在(可含安全裕度膨胀的)条件下解一次 LP，关键节点 xi>0 即 at_risk。"""
    sol = solve_slot_lp("Proposed", cfg, wp, decision_coeff, e, q, rho, critical, safety_boost=safety_boost)
    at_risk = [int(i) for i in np.flatnonzero(critical) if sol.xi[int(i)] > 1e-8]
    return {"certified": (sol.success and len(at_risk) == 0), "at_risk": at_risk}
