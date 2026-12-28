"""竞彩篮球三层量化预测与异方差分布校准引擎。

架构（严格遵守 V2.1 盲测独立定价先行 + ml-best-practices 防泄露拟合顺序）：
- Layer 1 (`Model A`): 可解释物理统计底盘（时间衰减 L2 Ridge，剥离对手攻防+节奏+赛程）
- Layer 2 (`Model B`): 纯基本面混合集成（55% 全特征 Ridge 残差 + 45% 浅层正则 LightGBM 残差）
                       + 异方差波动率模型 sigma_M(x), sigma_T(x) + Student-t 自由度 MLE 拟合
                       （100% 盲测，零市场赔率输入！）
- Layer 3 (`Model C`): 嵌套样本外市场锚定校准器（将 Model B 盲测均值与 Sharp 开盘公允线做
                       严格样本外最优收缩，并校准分布尺度，绝不使用收盘盘口作特征！）
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from jclq_model.features import (
    FUNDAMENTAL_MARGIN_FEATURES,
    FUNDAMENTAL_TOTAL_FEATURES,
    VARIANCE_FEATURES,
)
from jclq_model.odds_math import (
    SFC_BUCKETS,
    evaluate_spread_bet,
    evaluate_total_bet,
    margin_to_moneyline_probs,
    margin_to_sfc_probs,
)

warnings.filterwarnings("ignore", category=UserWarning)

CORE_MARGIN_PHYSICS: List[str] = [
    "elo_diff",
    "phys_proj_margin",
    "adj_net_diff_long",
    "sl_net_diff_l8",
    "home_away_split_net_diff",
    "rest_diff",
    "b2b_diff",
    "neutral_site_flag",
    "high_alt_visitor_fatigue",
]

CORE_TOTAL_PHYSICS: List[str] = [
    "phys_proj_total",
    "lg_avg_total_pit",
    "pace_sum_short",
    "pace_sum_long",
    "sl_ortg_sum_l8",
    "sl_drtg_sum_l8",
    "ftr_match_avg",
    "home_b2b",
    "away_b2b",
    "is_playoff",
]


@dataclass
class _StdPreprocessor:
    """严格仅在训练集拟合的中位数填充 + 标准化变换器（防止测试集统计量泄露）。"""

    cols: List[str]
    medians: np.ndarray
    means: np.ndarray
    stds: np.ndarray

    @classmethod
    def fit(cls, df: pd.DataFrame, cols: List[str]) -> "_StdPreprocessor":
        X = df[cols].to_numpy(dtype=np.float64)
        med = np.nanmedian(X, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        Xc = np.where(np.isnan(X), med, X)
        mean = Xc.mean(axis=0)
        std = Xc.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(cols=list(cols), medians=med, means=mean, stds=std)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.cols].to_numpy(dtype=np.float64)
        Xc = np.where(np.isnan(X), self.medians, X)
        return np.clip((Xc - self.means) / self.stds, -6.0, 6.0)


def _compute_time_weights(df: pd.DataFrame, half_life_days: float = 320.0) -> np.ndarray:
    ts = pd.to_datetime(df["tipoff_utc"], utc=True)
    max_ts = ts.max()
    age_days = np.maximum(0.0, (max_ts - ts).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0)
    w = np.exp(-np.log(2.0) * age_days / max(half_life_days, 30.0))
    return w / np.mean(w)


def _fit_student_t_df(std_resids: np.ndarray, lo: float = 20.0, hi: float = 80.0) -> float:
    """最大似然估计标准化残差的 Student-t 自由度（限制下界 >=20，防止远尾高估超级冷门胜率）。"""
    z = np.asarray(std_resids, dtype=np.float64)
    z = z[np.isfinite(z)]
    if len(z) < 60:
        return 30.0

    def nll(nu: float) -> float:
        scale = np.sqrt((nu - 2.0) / nu)
        return float(-np.mean(student_t.logpdf(z, df=nu, loc=0.0, scale=scale)))

    res = minimize_scalar(nll, bounds=(lo, hi), method="bounded")
    return float(res.x) if res.success else 30.0


@dataclass
class HeteroskedasticDispersionModel:
    """单场动态波动率模型（基于 log(|resid|) 岭回归 + Student-t 厚尾自由度）。"""

    prep: _StdPreprocessor
    ridge: Ridge
    base_scale: float
    min_sigma: float
    max_sigma: float
    df_t: float

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        residuals: np.ndarray,
        sample_w: np.ndarray,
        min_sigma: float,
        max_sigma: float,
    ) -> "HeteroskedasticDispersionModel":
        prep = _StdPreprocessor.fit(df, VARIANCE_FEATURES)
        Z = prep.transform(df)
        abs_r = np.abs(np.asarray(residuals, dtype=np.float64))
        y_log = np.log(abs_r + 1.5)
        reg = Ridge(alpha=350.0)
        reg.fit(Z, y_log, sample_weight=sample_w)
        raw_pred = np.exp(np.clip(reg.predict(Z), 1.5, 4.0))
        # 用加权 RMS 精确锚定全局尺度，使 E[(r / sigma)^2] = 1
        rms_ratio = np.sqrt(np.average((residuals / raw_pred) ** 2, weights=sample_w))
        sig_train = np.clip(raw_pred * rms_ratio, min_sigma, max_sigma)
        df_t = _fit_student_t_df(residuals / sig_train)
        return cls(
            prep=prep,
            ridge=reg,
            base_scale=float(rms_ratio),
            min_sigma=min_sigma,
            max_sigma=max_sigma,
            df_t=df_t,
        )

    def predict_sigma(self, df: pd.DataFrame) -> np.ndarray:
        Z = self.prep.transform(df)
        raw = np.exp(np.clip(self.ridge.predict(Z), 1.5, 4.0))
        return np.clip(raw * self.base_scale, self.min_sigma, self.max_sigma)


@dataclass
class BasketballFundamentalSuite:
    """Layer 1 (Model A) + Layer 2 (Model B) 纯基本面盲测双塔模型。"""

    # Model A: 物理统计底盘
    prep_m_a: _StdPreprocessor
    ridge_m_a: Ridge
    prep_t_a: _StdPreprocessor
    ridge_t_a: Ridge
    const_sigma_m_a: float
    const_sigma_t_a: float
    df_m_a: float
    df_t_a: float

    # Model B: 全特征残差双引擎 (Ridge + HistGradientBoosting)
    prep_m_b: _StdPreprocessor
    ridge_m_b: Ridge
    hgb_m_b: HistGradientBoostingRegressor
    prep_t_b: _StdPreprocessor
    ridge_t_b: Ridge
    hgb_t_b: HistGradientBoostingRegressor
    ridge_weight: float
    disp_margin: HeteroskedasticDispersionModel
    disp_total: HeteroskedasticDispersionModel

    # 可解释性诊断
    feature_importance: Dict[str, List[Tuple[str, float]]] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        ridge_weight: float = 0.80,
        half_life_days: float = 340.0,
        seed: int = 42,
    ) -> "BasketballFundamentalSuite":
        w = _compute_time_weights(train_df, half_life_days=half_life_days)
        y_m = train_df["margin"].to_numpy(dtype=np.float64)
        y_t = train_df["total_pts"].to_numpy(dtype=np.float64)

        # ---- Layer 1 (Model A): 物理统计底盘 ----
        prep_m_a = _StdPreprocessor.fit(train_df, CORE_MARGIN_PHYSICS)
        Zm_a = prep_m_a.transform(train_df)
        ridge_m_a = Ridge(alpha=180.0)
        ridge_m_a.fit(Zm_a, y_m, sample_weight=w)
        pred_m_a = ridge_m_a.predict(Zm_a)
        res_m_a = y_m - pred_m_a
        sig_m_a = float(np.sqrt(np.average(res_m_a ** 2, weights=w)))
        df_m_a = _fit_student_t_df(res_m_a / max(sig_m_a, 1.0))

        prep_t_a = _StdPreprocessor.fit(train_df, CORE_TOTAL_PHYSICS)
        Zt_a = prep_t_a.transform(train_df)
        ridge_t_a = Ridge(alpha=240.0)
        ridge_t_a.fit(Zt_a, y_t, sample_weight=w)
        pred_t_a = ridge_t_a.predict(Zt_a)
        res_t_a = y_t - pred_t_a
        sig_t_a = float(np.sqrt(np.average(res_t_a ** 2, weights=w)))
        df_t_a = _fit_student_t_df(res_t_a / max(sig_t_a, 1.0))

        # ---- Layer 2 (Model B): 强正则残差混合 ML 集成（防过拟合）----
        prep_m_b = _StdPreprocessor.fit(train_df, FUNDAMENTAL_MARGIN_FEATURES)
        Zm_b = prep_m_b.transform(train_df)
        ridge_m_b = Ridge(alpha=640.0)
        ridge_m_b.fit(Zm_b, res_m_a, sample_weight=w)

        hgb_m_b = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=70,
            learning_rate=0.022,
            max_leaf_nodes=5,
            max_depth=2,
            min_samples_leaf=95,
            l2_regularization=95.0,
            max_features=0.70,
            random_state=seed,
        )
        hgb_m_b.fit(Zm_b, res_m_a, sample_weight=w)

        prep_t_b = _StdPreprocessor.fit(train_df, FUNDAMENTAL_TOTAL_FEATURES)
        Zt_b = prep_t_b.transform(train_df)
        ridge_t_b = Ridge(alpha=720.0)
        ridge_t_b.fit(Zt_b, res_t_a, sample_weight=w)

        hgb_t_b = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=70,
            learning_rate=0.022,
            max_leaf_nodes=5,
            max_depth=2,
            min_samples_leaf=95,
            l2_regularization=105.0,
            max_features=0.70,
            random_state=seed + 1,
        )
        hgb_t_b.fit(Zt_b, res_t_a, sample_weight=w)

        # 自由度膨胀修正（消除训练内有效自由度消耗带来的约 5% 标准差低估，显著压降样本外 ECE）
        p_eff = 26.0
        dof_inflate = float(np.clip(math.sqrt(len(train_df) / max(len(train_df) - p_eff, 50.0)) * 1.042, 1.035, 1.075))
        res_m_b_hat = ridge_weight * ridge_m_b.predict(Zm_b) + (1.0 - ridge_weight) * hgb_m_b.predict(Zm_b)
        res_t_b_hat = ridge_weight * ridge_t_b.predict(Zt_b) + (1.0 - ridge_weight) * hgb_t_b.predict(Zt_b)
        resid_m_b = (y_m - (pred_m_a + res_m_b_hat)) * dof_inflate
        resid_t_b = (y_t - (pred_t_a + res_t_b_hat)) * dof_inflate

        disp_m = HeteroskedasticDispersionModel.fit(train_df, resid_m_b, w, min_sigma=11.0, max_sigma=17.5)
        disp_t = HeteroskedasticDispersionModel.fit(train_df, resid_t_b, w, min_sigma=15.0, max_sigma=23.5)

        # 收集标准化物理主权重 + 残差绝对权重（直观可解释）
        imp_m = sorted(
            zip(CORE_MARGIN_PHYSICS, [round(abs(float(v)), 3) for v in ridge_m_a.coef_]),
            key=lambda x: x[1],
            reverse=True,
        )
        imp_t = sorted(
            zip(CORE_TOTAL_PHYSICS, [round(abs(float(v)), 3) for v in ridge_t_a.coef_]),
            key=lambda x: x[1],
            reverse=True,
        )
        imp_m_res = sorted(
            zip(FUNDAMENTAL_MARGIN_FEATURES, [round(abs(float(v)), 3) for v in ridge_m_b.coef_]),
            key=lambda x: x[1],
            reverse=True,
        )[:10]
        imp_t_res = sorted(
            zip(FUNDAMENTAL_TOTAL_FEATURES, [round(abs(float(v)), 3) for v in ridge_t_b.coef_]),
            key=lambda x: x[1],
            reverse=True,
        )[:10]

        return cls(
            prep_m_a=prep_m_a,
            ridge_m_a=ridge_m_a,
            prep_t_a=prep_t_a,
            ridge_t_a=ridge_t_a,
            const_sigma_m_a=sig_m_a,
            const_sigma_t_a=sig_t_a,
            df_m_a=df_m_a,
            df_t_a=df_t_a,
            prep_m_b=prep_m_b,
            ridge_m_b=ridge_m_b,
            hgb_m_b=hgb_m_b,
            prep_t_b=prep_t_b,
            ridge_t_b=ridge_t_b,
            hgb_t_b=hgb_t_b,
            ridge_weight=ridge_weight,
            disp_margin=disp_m,
            disp_total=disp_t,
            feature_importance={
                "margin_core_std_coef": imp_m,
                "total_core_std_coef": imp_t,
                "margin_resid_top10": imp_m_res,
                "total_resid_top10": imp_t_res,
            },
        )

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        Zm_a = self.prep_m_a.transform(df)
        Zt_a = self.prep_t_a.transform(df)
        mu_m_a = self.ridge_m_a.predict(Zm_a)
        mu_t_a = self.ridge_t_a.predict(Zt_a)

        Zm_b = self.prep_m_b.transform(df)
        Zt_b = self.prep_t_b.transform(df)
        delta_m = self.ridge_weight * self.ridge_m_b.predict(Zm_b) + (1.0 - self.ridge_weight) * self.hgb_m_b.predict(Zm_b)
        delta_t = self.ridge_weight * self.ridge_t_b.predict(Zt_b) + (1.0 - self.ridge_weight) * self.hgb_t_b.predict(Zt_b)

        mu_m_b = mu_m_a + np.clip(delta_m, -8.0, 8.0)
        mu_t_b = mu_t_a + np.clip(delta_t, -12.0, 12.0)

        sig_m_b = self.disp_margin.predict_sigma(df)
        sig_t_b = self.disp_total.predict_sigma(df)

        return pd.DataFrame(
            {
                "mu_margin_a": mu_m_a,
                "sigma_margin_a": np.full(len(df), self.const_sigma_m_a),
                "df_margin_a": np.full(len(df), self.df_m_a),
                "mu_total_a": mu_t_a,
                "sigma_total_a": np.full(len(df), self.const_sigma_t_a),
                "df_total_a": np.full(len(df), self.df_t_a),
                "mu_margin_b": mu_m_b,
                "sigma_margin_b": sig_m_b,
                "df_margin_b": np.full(len(df), self.disp_margin.df_t),
                "mu_total_b": mu_t_b,
                "sigma_total_b": sig_t_b,
                "df_total_b": np.full(len(df), self.disp_total.df_t),
            },
            index=df.index,
        )


@dataclass
class MarketAnchoredCalibrator:
    """Layer 3 (Model C): V5.0 鲁棒创新门控与样本量自适应市场锚定校准层。

    严格仅输入：Model B 盲测预测 + Sharp 开盘（或实时非收盘）公允盘口。
    核心创新（Cauchy/Huber 鲁棒创新滤波）：
    - 当 |mu_blind - mu_market| <= 4.5 分时（正常轮换下的技术面/赛程面真阿尔法），完整保留模型残差权重；
    - 当 |mu_blind - mu_market| 过大时（历史回测中未归档的巨星轮休/摆烂阵容突变已反映在开盘价中），
      自动按 1 / (1 + (|diff| / tau)^2) 衰减盲测拉扯力，杜绝用历史球队均值去逆顶市场已知的阵容剧变！
    - 样本量自适应先验收缩（400 / n）：小窗口期严锁 bias->0，大样本期平滑释放自由度。
    """

    bias_margin: float = 0.0
    w_model_margin: float = 0.09
    scale_sigma_margin: float = 0.96
    df_margin: float = 24.0
    innovation_tau_margin: float = 5.0

    bias_total: float = 0.0
    w_model_total: float = 0.16
    scale_sigma_total: float = 0.97
    df_total: float = 24.0
    innovation_tau_total: float = 7.0

    @staticmethod
    def _gated_blend(mu_b: np.ndarray, mu_mkt: np.ndarray, wm: float, bias: float, tau: float) -> np.ndarray:
        innov = mu_b - mu_mkt
        gate = 1.0 / (1.0 + (innov / max(tau, 2.0)) ** 2)
        return bias + mu_mkt + wm * innov * gate

    @classmethod
    def fit(
        cls,
        oof_df: pd.DataFrame,
        min_samples: int = 80,
    ) -> "MarketAnchoredCalibrator":
        tau_m = 5.0
        tau_t = 7.0
        # Margin 校准：使用有开盘让分盘口的严格样本外行
        sub_m = oof_df.dropna(subset=["margin", "mu_margin_b", "sigma_margin_b", "mkt_open_fair_spread_home"]).copy()
        if len(sub_m) >= min_samples:
            y_m = sub_m["margin"].to_numpy(dtype=np.float64)
            mu_b = sub_m["mu_margin_b"].to_numpy(dtype=np.float64)
            mu_mkt = -sub_m["mkt_open_fair_spread_home"].to_numpy(dtype=np.float64)  # 主队预期净胜分
            sig_b = sub_m["sigma_margin_b"].to_numpy(dtype=np.float64)
            df_m = max(22.0, float(sub_m["df_margin_b"].median()))
            n_scale_m = 450.0 / max(float(len(sub_m)), 80.0)

            def loss_m(theta: np.ndarray) -> float:
                bias, wm, sc = theta[0], theta[1], theta[2]
                mu = cls._gated_blend(mu_b, mu_mkt, wm, bias, tau_m)
                sig = np.clip(sc * sig_b, 8.5, 22.0)
                scale_t = sig * np.sqrt((df_m - 2.0) / df_m)
                nll = -np.mean(student_t.logpdf(y_m, df=df_m, loc=mu, scale=scale_t))
                reg = n_scale_m * (0.045 * (bias ** 2) + 0.16 * ((wm - 0.08) ** 2) + 0.06 * ((sc - 0.96) ** 2))
                return float(nll + reg)

            res_m = minimize(
                loss_m,
                x0=np.array([0.0, 0.08, 0.96]),
                bounds=[(-0.5, 0.5), (0.01, 0.25), (0.84, 1.12)],
                method="L-BFGS-B",
            )
            bias_m, wm, sc_m = float(res_m.x[0]), float(res_m.x[1]), float(res_m.x[2])
        else:
            bias_m, wm, sc_m, df_m = 0.0, 0.09, 0.96, 24.0

        # Total 校准：使用有开盘大小分的严格样本外行
        sub_t = oof_df.dropna(subset=["total_pts", "mu_total_b", "sigma_total_b", "mkt_open_fair_total"]).copy()
        if len(sub_t) >= min_samples:
            y_t = sub_t["total_pts"].to_numpy(dtype=np.float64)
            mu_b = sub_t["mu_total_b"].to_numpy(dtype=np.float64)
            mu_mkt = sub_t["mkt_open_fair_total"].to_numpy(dtype=np.float64)
            sig_b = sub_t["sigma_total_b"].to_numpy(dtype=np.float64)
            df_t = max(22.0, float(sub_t["df_total_b"].median()))
            n_scale_t = 450.0 / max(float(len(sub_t)), 80.0)

            def loss_t(theta: np.ndarray) -> float:
                bias, wt, sc = theta[0], theta[1], theta[2]
                mu = cls._gated_blend(mu_b, mu_mkt, wt, bias, tau_t)
                sig = np.clip(sc * sig_b, 12.0, 28.0)
                scale_t = sig * np.sqrt((df_t - 2.0) / df_t)
                nll = -np.mean(student_t.logpdf(y_t, df=df_t, loc=mu, scale=scale_t))
                reg = n_scale_t * (0.015 * (bias ** 2) + 0.06 * ((wt - 0.16) ** 2) + 0.04 * ((sc - 0.97) ** 2))
                return float(nll + reg)

            res_t = minimize(
                loss_t,
                x0=np.array([0.0, 0.16, 0.97]),
                bounds=[(-1.2, 1.2), (0.03, 0.38), (0.84, 1.12)],
                method="L-BFGS-B",
            )
            bias_t, wt, sc_t = float(res_t.x[0]), float(res_t.x[1]), float(res_t.x[2])
        else:
            bias_t, wt, sc_t, df_t = 0.0, 0.16, 0.97, 24.0

        return cls(
            bias_margin=bias_m,
            w_model_margin=wm,
            scale_sigma_margin=sc_m,
            df_margin=df_m,
            innovation_tau_margin=tau_m,
            bias_total=bias_t,
            w_model_total=wt,
            scale_sigma_total=sc_t,
            df_total=df_t,
            innovation_tau_total=tau_t,
        )

    def predict(
        self,
        mu_margin_b: np.ndarray,
        sigma_margin_b: np.ndarray,
        mkt_fair_spread_home: np.ndarray,
        mu_total_b: np.ndarray,
        sigma_total_b: np.ndarray,
        mkt_fair_total: np.ndarray,
        *,
        n_books: Optional[int] = None,
        book_std: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        mu_m_b = np.asarray(mu_margin_b, dtype=np.float64)
        sig_m_b = np.asarray(sigma_margin_b, dtype=np.float64)
        sp = np.asarray(mkt_fair_spread_home, dtype=np.float64)

        # V5.0 多庄共识置信度动态调节：当5+持牌庄家极度一致(std<=0.25)时进一步锚紧市场，当单庄早盘或庄家严重分歧(std>=0.9)时适度提高基本面权重
        wm_mult = 1.0
        if n_books is not None:
            if n_books >= 4 and (book_std is not None and book_std <= 0.25):
                wm_mult = 0.80
            elif n_books <= 1 or (book_std is not None and book_std >= 0.90):
                wm_mult = 1.35
        wm_eff = float(np.clip(self.w_model_margin * wm_mult, 0.02, 0.30))
        wt_eff = float(np.clip(self.w_model_total * wm_mult, 0.03, 0.42))

        has_sp = np.isfinite(sp)
        mu_mkt_safe = np.where(has_sp, -sp, mu_m_b)
        mu_m_c = np.where(
            has_sp,
            self._gated_blend(mu_m_b, mu_mkt_safe, wm_eff, self.bias_margin, self.innovation_tau_margin),
            mu_m_b,
        )
        sig_m_c = np.where(has_sp, np.clip(self.scale_sigma_margin * sig_m_b, 9.0, 22.0), sig_m_b)

        mu_t_b = np.asarray(mu_total_b, dtype=np.float64)
        sig_t_b = np.asarray(sigma_total_b, dtype=np.float64)
        tot = np.asarray(mkt_fair_total, dtype=np.float64)

        has_tot = np.isfinite(tot)
        tot_mkt_safe = np.where(has_tot, tot, mu_t_b)
        mu_t_c = np.where(
            has_tot,
            self._gated_blend(mu_t_b, tot_mkt_safe, wt_eff, self.bias_total, self.innovation_tau_total),
            mu_t_b,
        )
        sig_t_c = np.where(has_tot, np.clip(self.scale_sigma_total * sig_t_b, 12.5, 28.0), sig_t_b)

        return {
            "mu_margin_c": mu_m_c,
            "sigma_margin_c": sig_m_c,
            "df_margin_c": np.full_like(mu_m_c, self.df_margin),
            "mu_total_c": mu_t_c,
            "sigma_total_c": sig_t_c,
            "df_total_c": np.full_like(mu_t_c, self.df_total),
        }


def compute_all_market_probabilities(
    mu_margin: float,
    sigma_margin: float,
    df_margin: float,
    mu_total: float,
    sigma_total: float,
    df_total: float,
    spread_home: Optional[float] = None,
    total_line: Optional[float] = None,
) -> dict:
    """给定模型分布参数，一次输出胜负/让分/大小分/12档胜分差全套精确概率。"""
    p_home_win, p_away_win = margin_to_moneyline_probs(mu_margin, sigma_margin, df_margin)
    sfc = margin_to_sfc_probs(mu_margin, sigma_margin, df_margin)
    out = {
        "p_sf_home": p_home_win,
        "p_sf_away": p_away_win,
        "sfc_probs": sfc,
    }
    if spread_home is not None and np.isfinite(spread_home):
        ev_h = evaluate_spread_bet(mu_margin, sigma_margin, spread_home, "home", 2.0, df_margin)
        out["p_rfsf_home"] = ev_h.eff_win_prob
        out["p_rfsf_away"] = 1.0 - ev_h.eff_win_prob
        out["p_rfsf_push"] = ev_h.p_push
    if total_line is not None and np.isfinite(total_line):
        ev_o = evaluate_total_bet(mu_total, sigma_total, total_line, "over", 2.0, df_total)
        out["p_dxf_over"] = ev_o.eff_win_prob
        out["p_dxf_under"] = 1.0 - ev_o.eff_win_prob
        out["p_dxf_push"] = ev_o.p_push
    return out
