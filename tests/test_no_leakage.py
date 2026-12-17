"""反事实防时间泄露单元测试（Counterfactual Time-Travel Leakage Audit）。

验证内容：
1. 选定切分时点 `cutoff_utc`，剧烈篡改所有 `tipoff_utc >= cutoff_utc` 的未来比分、三分与回合数；
2. 对原始表与篡改表分别运行 `build_point_in_time_features`；
3. 断言所有 `tipoff_utc < cutoff_utc` 的历史行在全部基本面、方差、红队诊断与开盘特征列上 100% 比特级一致（Max Abs Diff == 0.0）；
4. 同开球时间戳多场齐开隔离测试：篡改同一时刻第 1 场比赛赛果，不得影响同一时刻其余比赛的特征！
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from jclq_model.features import (
    DIAGNOSTIC_COLS,
    FUNDAMENTAL_MARGIN_FEATURES,
    FUNDAMENTAL_TOTAL_FEATURES,
    MARKET_OPEN_FEATURES,
    VARIANCE_FEATURES,
    build_point_in_time_features,
)

MASTER_CSV = Path(__file__).resolve().parents[1] / "data" / "clean" / "nba_master.csv"


def run_leakage_test() -> None:
    df = pd.read_csv(MASTER_CSV, dtype={"event_id": str})
    df["tipoff_utc"] = pd.to_datetime(df["tipoff_utc"], utc=True)

    # 1. 未来剧烈篡改反事实测试
    cutoff = pd.Timestamp("2025-11-15T00:00:00Z")
    df_tamp = df.copy()
    fut = df_tamp["tipoff_utc"] >= cutoff
    assert fut.sum() > 800, f"未来样本不足: {fut.sum()}"

    df_tamp.loc[fut, "home_pts"] = 180
    df_tamp.loc[fut, "away_pts"] = 60
    df_tamp.loc[fut, "total_pts"] = 240
    df_tamp.loc[fut, "margin"] = 120
    df_tamp.loc[fut, "h_ortg"] = 175.0
    df_tamp.loc[fut, "a_ortg"] = 65.0
    df_tamp.loc[fut, "pace_48"] = 125.0
    df_tamp.loc[fut, "h_tpm"] = 35.0
    df_tamp.loc[fut, "a_tpm"] = 0.0

    f_orig = build_point_in_time_features(df)
    f_tamp = build_point_in_time_features(df_tamp)

    past = f_orig["tipoff_utc"] < cutoff
    assert past.sum() > 2000, f"过去样本不足: {past.sum()}"

    all_cols = list(dict.fromkeys(
        FUNDAMENTAL_MARGIN_FEATURES + FUNDAMENTAL_TOTAL_FEATURES + VARIANCE_FEATURES + MARKET_OPEN_FEATURES + DIAGNOSTIC_COLS
    ))
    for col in all_cols:
        a = f_orig.loc[past, col].to_numpy(dtype=np.float64)
        b = f_tamp.loc[past, col].to_numpy(dtype=np.float64)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN 泄露于列 {col}"
        valid = ~np.isnan(a)
        max_diff = float(np.max(np.abs(a[valid] - b[valid]))) if np.any(valid) else 0.0
        assert max_diff == 0.0, f"[严重时间泄露] 列 {col} 最大偏差={max_diff}"

    # 2. 同开球时间戳多场齐开隔离测试
    dup_ts = df[df["tipoff_utc"].duplicated(keep=False)]["tipoff_utc"].iloc[50]
    same_idx = df.index[df["tipoff_utc"] == dup_ts].tolist()
    assert len(same_idx) >= 2
    df_same = df.copy()
    df_same.loc[same_idx[0], "home_pts"] = 199
    df_same.loc[same_idx[0], "away_pts"] = 50
    df_same.loc[same_idx[0], "h_ortg"] = 190.0

    sub_orig = build_point_in_time_features(df[df["tipoff_utc"] <= dup_ts])
    sub_same = build_point_in_time_features(df_same[df_same["tipoff_utc"] <= dup_ts])
    mask_ts = sub_orig["tipoff_utc"] == dup_ts
    for col in FUNDAMENTAL_MARGIN_FEATURES + FUNDAMENTAL_TOTAL_FEATURES:
        v1 = sub_orig.loc[mask_ts, col].to_numpy(dtype=np.float64)
        v2 = sub_same.loc[mask_ts, col].to_numpy(dtype=np.float64)
        assert np.allclose(v1, v2, equal_nan=True, atol=0.0, rtol=0.0), f"同开球时刻泄露于列 {col}"

    print(
        f"COUNTERFACTUAL LEAKAGE AUDIT: PASS! "
        f"(Tested {len(all_cols)} feature columns across {int(past.sum())} past games + same-tipoff isolation, Max Diff == 0.0)"
    )


if __name__ == "__main__":
    run_leakage_test()
