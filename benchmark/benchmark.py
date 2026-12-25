# -*- coding: utf-8 -*-
"""
Created on Tue Dec 22 15:10:01 2026

@author: WuYun
"""

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import itertools
import warnings

warnings.filterwarnings('ignore')


def four_parameter_logistic(x, bottom, top, ec50, hill_slope):
    return bottom + (top - bottom) / (1.0 + (x / ec50) ** hill_slope)


def _four_parameter_logistic_reparam(x, bottom, delta, ec50, hill_slope):
    return bottom + delta / (1.0 + (x / ec50) ** hill_slope)


def get_implicit_weights(y_true, y_pred, loss_type, f_scale=0.1):
    r = np.abs(y_true - y_pred)
    if loss_type == 'huber':
        return np.where(r <= f_scale, 1.0, f_scale / (r + 1e-9))
    elif loss_type == 'soft_l1':
        return 1.0 / np.sqrt(1.0 + (r / f_scale) ** 2)
    return np.ones_like(r)


def calc_weighted_r2(y_true, y_pred, weights):
    w_mean = np.average(y_true, weights=weights)
    ss_res = np.sum(weights * (y_true - y_pred) ** 2)
    ss_tot = np.sum(weights * (y_true - w_mean) ** 2)
    return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else -1.0


def calc_subset_r2(x_data, y_data, params, subset_indices):
    if params is None or len(subset_indices) == 0:
        return -1.0
    x_sub, y_sub = x_data[subset_indices], y_data[subset_indices]
    y_pred = four_parameter_logistic(x_sub, *params)
    ss_res = np.sum((y_sub - y_pred) ** 2)
    ss_tot = np.sum((y_sub - np.mean(y_sub)) ** 2)
    return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else -1.0


def fit_single_curve(x_data, y_data, min_positive_conc, weights=None, loss='linear', f_scale=0.1):
    try:
        sigma = 1.0 / np.sqrt(weights + 1e-9) if weights is not None else None
        p0 = [min(y_data), max(y_data) - min(y_data), np.median(x_data[x_data > 0]), 1.0]
        bounds = ([min(y_data) - 0.2, 1e-9, min_positive_conc * 0.01, 0.4],
                  [max(y_data) + 0.2, max(y_data) * 2.5, max(x_data) * 100.0, 5.0])

        params_reparam, pcov = curve_fit(
            _four_parameter_logistic_reparam, x_data, y_data,
            p0=p0, bounds=bounds, sigma=sigma,
            loss=loss, f_scale=f_scale,
            maxfev=15000, absolute_sigma=True if sigma is not None else False
        )

        bottom, delta, ec50, hill_slope = params_reparam
        top = bottom + delta
        params = [bottom, top, ec50, hill_slope]

        if pcov is not None and np.isfinite(pcov[2, 2]) and pcov[2, 2] >= 0:
            ec50_se = np.sqrt(pcov[2, 2])
        else:
            ec50_se = np.nan

        y_pred = four_parameter_logistic(x_data, *params)

        if weights is not None and loss == 'linear':
            r_squared = calc_weighted_r2(y_data, y_pred, weights)
        else:
            implicit_w = get_implicit_weights(y_data, y_pred, loss, f_scale)
            r_squared = calc_weighted_r2(y_data, y_pred, implicit_w)

        return params, r_squared, ec50_se
    except Exception:
        return None, -1.0, np.nan


def fit_lts(x_data, y_data, min_pos_conc):
    best_ssr, best_params, best_idx, best_se = np.inf, None, [], np.nan
    subset_size = min(5, len(x_data) - 1)
    for subset in itertools.combinations(range(len(x_data)), subset_size):
        idx = list(subset)
        x_sub, y_sub = x_data[idx], y_data[idx]
        p, _, se = fit_single_curve(x_sub, y_sub, min_pos_conc, loss='linear')
        if p is not None:
            y_pred = four_parameter_logistic(x_sub, *p)
            ssr = np.sum((y_sub - y_pred) ** 2)
            if ssr < best_ssr:
                best_ssr = ssr
                best_params = p
                best_idx = idx
                best_se = se
    if best_params is not None:
        return best_params, calc_subset_r2(x_data, y_data, best_params, best_idx), best_se
    return None, -1.0, np.nan


def fit_rgs(x_data, y_data, min_pos_conc):
    p_ols, r2_ols, se_ols = fit_single_curve(x_data, y_data, min_pos_conc, loss='linear')
    if p_ols is None or r2_ols < 0:
        return None, -1.0, np.nan

    rgs_scores = []
    for i in range(len(x_data)):
        x_temp, y_temp = np.delete(x_data, i), np.delete(y_data, i)
        _, r2_i, _ = fit_single_curve(x_temp, y_temp, min_pos_conc, loss='linear')
        rgs_scores.append(max(0.0, (r2_i if r2_i is not None else 0.0) - r2_ols))

    rgs_scores = np.array(rgs_scores)
    outliers = np.where(rgs_scores >= 0.1)[0]
    weights = np.ones_like(rgs_scores)

    if len(outliers) == 1:
        weights[outliers[0]] = 0.0
    else:
        weights = np.exp(-10.0 * rgs_scores)

    if np.sum(weights > 1e-6) >= 4:
        return fit_single_curve(x_data, y_data, min_pos_conc, weights=weights, loss='linear')
    else:
        return p_ols, r2_ols, se_ols


def get_biological_score(params, r2, min_x, max_x, drop_threshold=0.3):
    if params is None or r2 <= 0:
        return -1.0
    bottom, top, ec50, hill_slope = params
    if top <= bottom:
        return -1.0
    pred_max = four_parameter_logistic(min_x, bottom, top, ec50, hill_slope)
    pred_min = four_parameter_logistic(max_x, bottom, top, ec50, hill_slope)
    if (pred_max - pred_min) < drop_threshold:
        return -1.0
    return max(0.0, min(1.0, r2))


# Simulated Dataset Generation
def generate_advanced_target_dataset(n_samples=2000, scenario='multi_outliers', seed=42):
    np.random.seed(seed)
    base_concs = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    dataset = []
    for i in range(n_samples):
        concs = base_concs.copy()
        true_top = np.random.uniform(0.9, 1.0)
        true_bottom = np.random.uniform(0.0, 0.15)
        true_hill = np.random.uniform(0.8, 2.0)

        if scenario == 'incomplete_plateau':
            true_ec50 = 10 ** np.random.choice([np.random.uniform(-1.8, -1.0),
                                                 np.random.uniform(2.0, 2.8)])
        else:
            true_ec50 = 10 ** np.random.uniform(-0.8, 1.8)

        y_ideal = four_parameter_logistic(concs, true_bottom, true_top, true_ec50, true_hill)

        if scenario == 'heteroscedastic':
            noise = np.random.normal(0, 0.03 + 0.08 * y_ideal)
        else:
            noise = np.random.normal(0, 0.08, size=len(concs))

        y_noisy = y_ideal + noise

        if scenario != 'clean':
            out_indices = np.random.choice(range(1, len(concs) - 1), size=2, replace=False)
            for idx in out_indices:
                y_noisy[idx] += np.random.choice([-1, 1]) * np.random.uniform(0.4, 0.7)

        if scenario == 'structured_nonbinding':
            trend = np.linspace(0.0, np.random.uniform(0.30, 0.50), len(concs))
            y_noisy = y_noisy + trend

        if scenario == 'missing_data':
            drop_idx = np.random.randint(0, len(concs))
            concs = np.delete(concs, drop_idx)
            y_noisy = np.delete(y_noisy, drop_idx)

        y_max = np.max(y_noisy)
        dataset.append({
            'ID': f'Target_{i}', 'x': concs,
            'y_norm': y_noisy / y_max if y_max > 0 else y_noisy,
            'true_ec50': true_ec50
        })
    return dataset


def generate_null_dataset(n_samples=2000, seed=1024):
    np.random.seed(seed)
    concs = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    dataset = []
    for i in range(n_samples):
        base_val = np.random.uniform(0.8, 1.2)
        y_noisy = base_val + np.random.normal(0, 0.15, size=len(concs))
        y_max = np.max(y_noisy)
        dataset.append({
            'ID': f'Null_{i}', 'x': concs,
            'y_norm': y_noisy / y_max if y_max > 0 else y_noisy
        })
    return dataset


# Benchmark Evaluation
ALGOS = ['OLS', 'L1', 'Huber', 'LTS', 'RGS']
MIN_POS_CONC = 0.01


def compute_null_baseline(null_dataset, matched_fpr=0.10):
    scores_null = {a: [] for a in ALGOS}
    for d in null_dataset:
        x, y = d['x'], d['y_norm']
        min_x, max_x = np.min(x), np.max(x)

        p_ols, r2_ols, _ = fit_single_curve(x, y, MIN_POS_CONC, loss='linear')
        p_l1, r2_l1, _   = fit_single_curve(x, y, MIN_POS_CONC, loss='soft_l1', f_scale=0.1)
        p_hub, r2_hub, _ = fit_single_curve(x, y, MIN_POS_CONC, loss='huber', f_scale=0.1)
        p_lts, r2_lts, _ = fit_lts(x, y, MIN_POS_CONC)
        p_rgs, r2_rgs, _ = fit_rgs(x, y, MIN_POS_CONC)

        for a, p, r2 in zip(ALGOS,
                            [p_ols, p_l1, p_hub, p_lts, p_rgs],
                            [r2_ols, r2_l1, r2_hub, r2_lts, r2_rgs]):
            scores_null[a].append(get_biological_score(p, r2, min_x, max_x))

    n_null = len(null_dataset)
    baseline = {}
    for a in ALGOS:
        n_sc = np.array(scores_null[a])
        fpr = (np.sum(n_sc >= 0.8) / n_null) * 100.0
        sorted_null = np.sort(n_sc)[::-1]
        idx = min(int(matched_fpr * n_null), n_null - 1)
        cutoff = sorted_null[idx]
        baseline[a] = {'fpr': fpr, 'cutoff': cutoff}
    return baseline


def run_rigorous_benchmark(target_dataset, null_baseline):
    scores_target = {a: [] for a in ALGOS}
    raw_r2_target = {a: [] for a in ALGOS}
    drop_ok_target = {a: [] for a in ALGOS}
    pred_ec50s = {a: [] for a in ALGOS}
    pred_ses = {a: [] for a in ALGOS}

    true_ec50_list = [d['true_ec50'] for d in target_dataset]

    for d in target_dataset:
        x, y = d['x'], d['y_norm']
        min_x, max_x = np.min(x), np.max(x)

        p_ols, r2_ols, se_ols = fit_single_curve(x, y, MIN_POS_CONC, loss='linear')
        p_l1, r2_l1, se_l1   = fit_single_curve(x, y, MIN_POS_CONC, loss='soft_l1', f_scale=0.1)
        p_hub, r2_hub, se_hub = fit_single_curve(x, y, MIN_POS_CONC, loss='huber', f_scale=0.1)
        p_lts, r2_lts, se_lts = fit_lts(x, y, MIN_POS_CONC)
        p_rgs, r2_rgs, se_rgs = fit_rgs(x, y, MIN_POS_CONC)

        for a, p, r2, se in zip(
            ALGOS,
            [p_ols, p_l1, p_hub, p_lts, p_rgs],
            [r2_ols, r2_l1, r2_hub, r2_lts, r2_rgs],
            [se_ols, se_l1, se_hub, se_lts, se_rgs]
        ):
            sc = get_biological_score(p, r2, min_x, max_x)
            scores_target[a].append(sc)
            raw_r2_target[a].append(r2 if r2 is not None else -1.0)
            drop_ok_target[a].append(sc >= 0.0)
            pred_ec50s[a].append(p[2] if (p is not None and sc > 0) else np.nan)
            pred_ses[a].append(se if (p is not None and sc > 0) else np.nan)

    summary = []
    n_targets = len(target_dataset)
    true_ec50s = np.array(true_ec50_list)
    log_true = np.log10(true_ec50s)
    LOG_TOL = np.log10(5.0)

    for a in ALGOS:
        t_sc = np.array(scores_target[a])
        t_r2 = np.array(raw_r2_target[a])
        drop_ok = np.array(drop_ok_target[a], dtype=bool)   
        preds = np.array(pred_ec50s[a], dtype=float)
        ses = np.array(pred_ses[a], dtype=float)

        fpr = null_baseline[a]['fpr']
        cutoff = null_baseline[a]['cutoff']

        passed_target = (t_sc >= 0.8)
        fnr = ((n_targets - np.sum(passed_target)) / n_targets) * 100.0

        claimed = (t_sc >= cutoff) & drop_ok

        quality_r2_only = (t_r2 >= 0.8) & drop_ok
        recovery_r2_only = (np.sum(claimed & quality_r2_only) / n_targets) * 100.0

        with np.errstate(divide='ignore', invalid='ignore'):
            signed_log_err = np.log10(preds) - log_true
            abs_log_err = np.abs(signed_log_err)

        quality_double = (t_r2 >= 0.8) & drop_ok & (abs_log_err <= LOG_TOL)
        true_recovery_rate = (np.sum(claimed & quality_double) / n_targets) * 100.0

        valid_mask = np.isfinite(signed_log_err)
        if np.sum(valid_mask) > 0:
            s_err = signed_log_err[valid_mask]
            a_err = abs_log_err[valid_mask]
            bias_med = np.median(s_err)
            abs_med = np.median(a_err)
            q25, q75 = np.percentile(a_err, [25, 75])
            iqr_val = q75 - q25
            rmse_val = np.sqrt(np.mean(s_err ** 2))

            ci_mask = valid_mask & np.isfinite(ses) & (preds > 0)
            if np.sum(ci_mask) > 0:
                log_se = ses[ci_mask] / (preds[ci_mask] * np.log(10.0))
                log_p = np.log10(preds[ci_mask])
                log_t = log_true[ci_mask]
                in_ci = (log_t >= (log_p - 1.96 * log_se)) & (log_t <= (log_p + 1.96 * log_se))
                ci_cov = np.mean(in_ci) * 100.0
            else:
                ci_cov = np.nan
        else:
            bias_med = abs_med = iqr_val = rmse_val = ci_cov = np.nan

        summary.append({
            'Method': a,
            'FNR (%)': round(fnr, 2),
            'FPR (%)': round(fpr, 2),
            'Recov (R²≥0.8) (%)': round(recovery_r2_only, 2),
            'True Recov (%)': round(true_recovery_rate, 2),
            'Log10 Bias': round(bias_med, 3),
            'Abs Err Med (IQR)': f"{abs_med:.3f} ({iqr_val:.3f})",
            'Log10 RMSE': round(rmse_val, 3),
            '95% CI Cov (%)': round(ci_cov, 2) if np.isfinite(ci_cov) else np.nan
        })

    return pd.DataFrame(summary)


if __name__ == '__main__':
    TOTAL = 2000

    scenarios = [
        ('Multiple Outliers',               'multi_outliers'),
        ('Heteroscedastic Noise',           'heteroscedastic'),
        ('Missing Observations',            'missing_data'),
        ('Incomplete Plateaus',             'incomplete_plateau'),
        ('Structured Non-binding Responses', 'structured_nonbinding')
    ]

    null_data = generate_null_dataset(n_samples=TOTAL, seed=2026)
    null_baseline = compute_null_baseline(null_data, matched_fpr=0.10)

    all_results = []
    for title, sc_key in scenarios:
        print("\n" + "=" * 115)
        print(f"BENCHMARK SCENARIO: {title}")
        print("=" * 115)
        target_data = generate_advanced_target_dataset(n_samples=TOTAL, scenario=sc_key, seed=42)
        res_df = run_rigorous_benchmark(target_data, null_baseline)
        print(res_df.to_string(index=False))
        res_df.insert(0, 'Scenario', title)
        all_results.append(res_df)

    final_df = pd.concat(all_results, ignore_index=True)
    final_df.to_csv('benchmark_full_metrics.csv', index=False)