"""数学闭合性单元测试（去水、让分/大小分、12 档胜分差、荷兰式覆盖与公允线反演）。"""

from __future__ import annotations

import math

import numpy as np

from jclq_model.odds_math import (
    SFC_BUCKETS,
    actual_margin_to_sfc_index,
    devig_multi_way,
    devig_two_way,
    evaluate_dutching_combo,
    evaluate_spread_bet,
    evaluate_total_bet,
    margin_to_discrete_pmf,
    margin_to_moneyline_probs,
    margin_to_sfc_probs,
    odds_to_fair_spread_home,
    odds_to_fair_total,
)


def run_tests() -> None:
    # 1. 双边与多边去水严格闭合
    dv = devig_two_way(1.70, 1.70, method="power")
    assert abs(dv.prob_a - 0.5) < 1e-9 and abs(dv.prob_b - 0.5) < 1e-9
    assert abs(dv.return_rate - 0.85) < 1e-9

    dv_asym = devig_two_way(1.48, 1.99, method="power")
    assert abs((dv_asym.prob_a + dv_asym.prob_b) - 1.0) < 1e-9
    assert dv_asym.prob_a > dv_asym.prob_b

    p12 = devig_multi_way([5.3, 5.5, 10.0, 20.0, 29.0, 40.0, 3.75, 3.85, 5.9, 10.0, 16.0, 18.0])
    assert abs(float(p12.sum()) - 1.0) < 1e-9 and np.all(p12 > 0)

    # 2. 胜负与 12 档胜分差概率严格自洽闭合
    for mu in (-14.5, -3.2, 0.0, 4.8, 16.0):
        ph, pa = margin_to_moneyline_probs(mu, 13.8, 16.0)
        assert abs((ph + pa) - 1.0) < 1e-9
        sfc = margin_to_sfc_probs(mu, 13.8, 16.0)
        assert len(sfc) == 12
        assert abs(sum(sfc.values()) - 1.0) < 1e-9
        away_sum = sum(sfc[k] for k in SFC_BUCKETS[:6])
        home_sum = sum(sfc[k] for k in SFC_BUCKETS[6:])
        assert abs(away_sum - pa) < 1e-8, f"客胜分差和 {away_sum} != 客胜率 {pa}"
        assert abs(home_sum - ph) < 1e-8, f"主胜分差和 {home_sum} != 主胜率 {ph}"

    # 3. 让分与大小分（含 .5 盘与整数走水盘）互补校验
    sp_h = evaluate_spread_bet(mu_margin=5.5, sigma_margin=13.5, spread_home=-4.5, side="home", odds=1.91)
    sp_a = evaluate_spread_bet(mu_margin=5.5, sigma_margin=13.5, spread_home=-4.5, side="away", odds=1.91)
    assert sp_h.p_push == 0.0 and abs((sp_h.p_win + sp_a.p_win) - 1.0) < 1e-9
    assert sp_h.p_win > 0.5  # 预测主赢 5.5 > 让 4.5

    sp_int_h = evaluate_spread_bet(mu_margin=4.0, sigma_margin=13.5, spread_home=-4.0, side="home", odds=1.91)
    sp_int_a = evaluate_spread_bet(mu_margin=4.0, sigma_margin=13.5, spread_home=-4.0, side="away", odds=1.91)
    assert sp_int_h.p_push > 0.01
    assert abs((sp_int_h.p_win + sp_int_h.p_push + sp_int_a.p_win) - 1.0) < 1e-9

    tot_o = evaluate_total_bet(mu_total=228.0, sigma_total=18.5, total_line=225.5, side="over", odds=1.70)
    tot_u = evaluate_total_bet(mu_total=228.0, sigma_total=18.5, total_line=225.5, side="under", odds=1.70)
    assert abs((tot_o.p_win + tot_u.p_win) - 1.0) < 1e-9 and tot_o.p_win > 0.5

    # 4. 公允线反演自洽性：反演出的公允盘口代回 CDF 必须得到去水概率
    fair_t = odds_to_fair_total(225.5, 1.83, 2.00, sigma_total=18.5, df_total=18.0)
    assert fair_t > 225.5  # 大分低水 -> 公允总分应高于 225.5
    p_check = evaluate_total_bet(fair_t, 18.5, 225.5, "over", 2.0, 18.0).p_win
    assert abs(p_check - devig_two_way(1.83, 2.00).prob_a) < 1e-5

    fair_sp = odds_to_fair_spread_home(-4.5, 1.83, 2.00, sigma_margin=13.8, df_margin=16.0)
    assert fair_sp < -4.5  # 主让分低水 -> 公允主让更深（更负）
    p_sp_check = evaluate_spread_bet(-fair_sp, 13.8, -4.5, "home", 2.0, 16.0).p_win
    assert abs(p_sp_check - devig_two_way(1.83, 2.00).prob_a) < 1e-5

    # 5. 荷兰式双档覆盖（等赔率精确分配验证）
    dutch = evaluate_dutching_combo(["主胜1-5", "主胜6-10"], [3.75, 3.85], [0.28, 0.27])
    assert abs(sum(dutch.stake_weights) - 1.0) < 1e-9
    # 任一档命中总返还都严格等于 effective_odds
    assert abs(dutch.stake_weights[0] * 3.75 - dutch.effective_odds) < 1e-9
    assert abs(dutch.stake_weights[1] * 3.85 - dutch.effective_odds) < 1e-9
    assert dutch.effective_odds > 1.70

    # 6. 净胜分分档映射边界检验
    assert actual_margin_to_sfc_index(-26) == 5
    assert actual_margin_to_sfc_index(-1) == 0
    assert actual_margin_to_sfc_index(1) == 6
    assert actual_margin_to_sfc_index(26) == 11

    # 7. V4.4 NBA 关键卡盘数字（3/5/6/7/8分）离散分布严格闭合、镜像对称与犯规战术密度特征检验
    for mu_k in (-6.5, 0.0, 5.8):
        pmf = margin_to_discrete_pmf(mu_k, 13.6, 16.0)
        ph_k, pa_k = margin_to_moneyline_probs(mu_k, 13.6, 16.0)
        assert 0 not in pmf
        assert abs(sum(pmf.values()) - 1.0) < 1e-11
        assert abs(sum(v for k, v in pmf.items() if k > 0) - ph_k) < 1e-11
        assert abs(sum(v for k, v in pmf.items() if k < 0) - pa_k) < 1e-11
        sp_kh = evaluate_spread_bet(mu_k, 13.6, -5.5, "home", 1.75, 16.0, key_number_calibration=True)
        sp_ka = evaluate_spread_bet(mu_k, 13.6, -5.5, "away", 1.65, 16.0, key_number_calibration=True)
        assert abs((sp_kh.p_win + sp_ka.p_win) - 1.0) < 1e-11
        sp_int6_h = evaluate_spread_bet(mu_k, 13.6, -6.0, "home", 1.75, 16.0, key_number_calibration=True)
        sp_int6_a = evaluate_spread_bet(mu_k, 13.6, -6.0, "away", 1.75, 16.0, key_number_calibration=True)
        assert abs((sp_int6_h.p_win + sp_int6_h.p_push + sp_int6_a.p_win) - 1.0) < 1e-11
    pmf_zero = margin_to_discrete_pmf(0.0, 13.6, 16.0)
    assert abs(pmf_zero[7] - pmf_zero[-7]) < 1e-12
    assert pmf_zero[7] > pmf_zero[1], "NBA 终场战术犯规下 7 分关键数字概率密度应高于 1 分差"

    print("ODDS MATH UNIT TESTS: ALL PASS!")


if __name__ == "__main__":
    run_tests()
