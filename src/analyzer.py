# -*- coding: utf-8 -*-
"""
Contains all data processing and analysis classes for the application.

@author: WuYun
Created on Sat Jun 28 15:05:18 2025
"""

import os
import time
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib_venn import venn2, venn2_circles
from statsmodels.stats.multitest import multipletests
from adjustText import adjust_text 
from sklearn.preprocessing import quantile_transform
import requests
import json
import warnings
import itertools  

# Correctly imports from the ollama.py file in the same directory.
from ollama import OllamaChatbot

# Suppress specific runtime warnings for cleaner output
warnings.filterwarnings('ignore', category=RuntimeWarning)

# --- Global Matplotlib Drawing Parameters ---
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.linewidth'] = 3
plt.rcParams['figure.titlesize'] = 10
plt.rcParams['axes.titlesize'] = 40
plt.rcParams['axes.labelsize'] = 30
plt.rcParams['legend.fontsize'] = 16  
plt.rcParams['figure.dpi'] = 600

class DataProcessor:
    @staticmethod
    def calculate_mean(row):
        valid_values = row.dropna()
        return valid_values.mean() if len(valid_values) >= 2 else np.nan
    
    @staticmethod
    def calculate_sd(row):
        valid_values = row.dropna()
        return valid_values.std(ddof=1) if len(valid_values) >= 2 else np.nan
    
    @staticmethod
    def calculate_cv(row):
        valid_values = row.dropna()
        if len(valid_values) < 2: return np.nan
        mean = valid_values.mean()
        if mean == 0: return np.nan
        return (valid_values.std(ddof=1) / mean) * 100
        
    @staticmethod
    def process_replicates_with_outlier_removal(row, cv_threshold=30):
        valid_values = row.dropna()
        if len(valid_values) < 2:
            return np.nan, np.nan, np.nan
        mean1 = valid_values.mean()
        if pd.isna(mean1):
            return np.nan, np.nan, np.nan        
        sd1 = valid_values.std(ddof=1)
        if mean1 == 0:
            return mean1, sd1, np.nan        
        cv1 = (sd1 / mean1) * 100
        if len(valid_values) != 3 or cv1 <= cv_threshold:
            return mean1, sd1, cv1
        if len(valid_values) == 3 and cv1 > cv_threshold:
            deviations = abs(valid_values - mean1)
            remaining_values = valid_values.drop(deviations.idxmax())
            mean2 = remaining_values.mean()
            sd2 = remaining_values.std(ddof=1)            
            if pd.isna(mean2) or mean2 == 0:
                return mean2, sd2, np.nan            
            cv2 = (sd2 / mean2) * 100
            if cv2 <= cv_threshold:
                return mean2, sd2, cv2
        return np.nan, np.nan, np.nan

    @staticmethod
    def load_tsv_data(file_path, id_col_name="PG.ProteinAccessions", gene_symbol_col_name="PG.Genes", num_data_columns=None, normalization_method='TIC'):
        df = pd.read_table(file_path, header=0, index_col=None)
        id_col = df[id_col_name]
        gene_symbol_col = df[gene_symbol_col_name]
        
        data_cols = df.iloc[:, -num_data_columns:] if num_data_columns and num_data_columns > 0 else df.drop(columns=[id_col_name, gene_symbol_col_name])
        data_cols = data_cols.apply(pd.to_numeric, errors='coerce')
        
        if normalization_method == 'TIC':
            col_sums = data_cols.sum(skipna=True)
            col_sums[col_sums == 0] = 1 
            data_cols = data_cols / col_sums
        elif normalization_method == 'Quantile':
            data_filled = data_cols.fillna(0)
            data_normalized = pd.DataFrame(
                quantile_transform(data_filled, output_distribution='normal', n_quantiles=min(len(data_filled), 1000)),
                columns=data_cols.columns, index=data_cols.index
            )
            data_normalized[data_cols.isna()] = np.nan
            data_cols = data_normalized
        elif normalization_method != 'None' and normalization_method is not None:
             raise ValueError(f"Unknown normalization method: {normalization_method}")
            
        return id_col, gene_symbol_col, data_cols

    @staticmethod
    def filter_immunoglobulins(id_col, gene_symbol_col, data_cols):
        ig_prefixes = ('IG', 'IGH', 'IGK', 'IGL', 'IGJ', 'IGV', 'IGHD', 'IGHJ', 'IGHV', 'IGKC', 'IGLC', 'IGHA', 'IGHE', 'IGHG')
        mask = gene_symbol_col.astype(str).str.upper().apply(lambda x: x.startswith(ig_prefixes))
        return id_col[~mask], gene_symbol_col[~mask], data_cols[~mask], mask.sum()

    @staticmethod
    def filter_valid_data(data_df, replicates_per_condition, max_nan_allowed=1, max_cv=30):
        num_conditions = data_df.shape[1] // replicates_per_condition
        valid_mask = pd.Series([True] * len(data_df), index=data_df.index)
        
        for i in range(num_conditions):
            start_col, end_col = i * replicates_per_condition, (i + 1) * replicates_per_condition
            cond_data = data_df.iloc[:, start_col:end_col]
            nan_count = cond_data.isna().sum(axis=1)
            cv = cond_data.apply(DataProcessor.calculate_cv, axis=1)
            valid_mask &= (nan_count <= max_nan_allowed) & ((cv <= max_cv) | cv.isna())
        
        return valid_mask

class DoseResponseAnalyzer:
    """Performs dose-response analysis, including robust curve fitting variants."""
    def __init__(self):
        self.conc =[]
        self.samples = 0
        self.repetition = 0
        self.data_cols = None
        self.id_col = None
        self.gene_symbol_col = None
        self.progress_callback = None
        self.log_callback = None
        self.filter_ig = True
        self.fit_results_df = None
        
    def set_progress_callback(self, callback): self.progress_callback = callback
    def set_log_callback(self, callback): self.log_callback = callback
    def log(self, message):
        if self.log_callback: self.log_callback(message)
        else: print(message)
    def update_progress(self, value, max_value=100):
        if self.progress_callback: self.progress_callback(value, max_value)
    
    def set_parameters(self, conc, samples, repetition, filter_ig=True):
        self.conc =[float(c.strip()) for c in conc.split(",")]
        self.samples = int(samples)
        self.repetition = int(repetition)
        self.filter_ig = filter_ig
        
    def load_data(self, file_path, normalization_method='TIC'):
        try:
            num_data_columns = self.samples * self.repetition
            id_col, gene_symbol_col, data_cols = DataProcessor.load_tsv_data(file_path, num_data_columns=num_data_columns, normalization_method=normalization_method)
            
            self.log(f"Loaded {len(id_col)} proteins from {os.path.basename(file_path)}.")
            self.log(f"Using normalization method: {normalization_method}")

            if self.filter_ig:
                id_col, gene_symbol_col, data_cols, filtered_count = DataProcessor.filter_immunoglobulins(id_col, gene_symbol_col, data_cols)
                self.log(f"Filtered out {filtered_count} immunoglobulin proteins. {len(id_col)} remaining.")
            
            self.data_cols = data_cols.reset_index(drop=True)
            self.id_col = id_col.reset_index(drop=True)
            self.gene_symbol_col = gene_symbol_col.reset_index(drop=True)
            return True
        except Exception as e:
            self.log(f"Data loading failed: {str(e)}")
            return False
        
    def process_data(self):
        mean_df = pd.DataFrame({'ID': self.id_col, 'Gene': self.gene_symbol_col})
        sd_df = pd.DataFrame({'ID': self.id_col})
        cv_df = pd.DataFrame({'ID': self.id_col})
        
        total_steps = len(self.conc)
        for i, conc_val in enumerate(self.conc):
            cols = self.data_cols.columns[i*self.repetition:(i+1)*self.repetition]
            cond_data = self.data_cols[cols]
            results = cond_data.apply(DataProcessor.process_replicates_with_outlier_removal, axis=1)

            mean_df[f"Cond_{conc_val}"] = results.apply(lambda x: x[0])
            sd_df[f"Cond_{conc_val}"] = results.apply(lambda x: x[1])
            cv_df[f"Cond_{conc_val}"] = results.apply(lambda x: x[2])

            self.update_progress(int((i + 1) / total_steps * 100))
            
        return mean_df, sd_df, cv_df
    
    def get_valid_points(self, mean_df, sd_df, cv_df):
        valid_points =[]
        for i in range(len(mean_df)):
            protein_id = mean_df.iloc[i]['ID']
            gene_symbol = mean_df.iloc[i]['Gene']
            valid_x, valid_y, valid_error = [], [],[]
            
            for j, conc_val in enumerate(self.conc):
                mean_val = mean_df.iloc[i, j + 2] 
                sd_val = sd_df.iloc[i, j + 1]
                if pd.notna(mean_val):
                    valid_x.append(conc_val)
                    valid_y.append(mean_val)
                    valid_error.append(sd_val if pd.notna(sd_val) else 0)

            valid_points.append({'ID': protein_id, 'Gene': gene_symbol, 'x_values': valid_x, 'y_values': valid_y, 'error_values': valid_error})
        return pd.DataFrame(valid_points)
    
    def four_parameter_logistic(self, x, bottom, top, ec50, hill_slope):
        return bottom + (top - bottom) / (1 + (x / ec50)**hill_slope)

    def _four_parameter_logistic_reparam(self, x, bottom, delta, ec50, hill_slope):
        return bottom + delta / (1 + (x / ec50)**hill_slope)

    def normalize_protein_data(self, y_values):
        if not y_values: return[], 0, 0, 0
        y_min, y_max = min(y_values), max(y_values)
        if y_max == 0:
            return[0.5] * len(y_values), 1, y_min, y_max
        normalized_y = [y / y_max for y in y_values]
        return normalized_y, y_max, y_min, y_max

    def get_implicit_weights(self, y_true, y_pred, loss_type, f_scale=0.1):
        r = np.abs(y_true - y_pred)
        if loss_type == 'huber':
            return np.where(r <= f_scale, 1.0, f_scale / (r + 1e-9))
        elif loss_type == 'soft_l1':  
            return 1.0 / np.sqrt(1.0 + (r / f_scale)**2)
        else:
            return np.ones_like(r)

    def calc_weighted_r2(self, y_true, y_pred, weights):
        w_mean = np.average(y_true, weights=weights)
        ss_res = np.sum(weights * (y_true - y_pred)**2)
        ss_tot = np.sum(weights * (y_true - w_mean)**2)
        return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    def calc_subset_r2(self, x_data, y_data, params, subset_indices):
        if params is None or len(subset_indices) == 0: return -1
        x_sub = np.array(x_data)[subset_indices]
        y_sub = np.array(y_data)[subset_indices]
        y_pred = self.four_parameter_logistic(x_sub, *params)
        ss_res = np.sum((y_sub - y_pred)**2)
        ss_tot = np.sum((y_sub - np.mean(y_sub))**2)
        return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    def _fit_single_curve(self, x_data, y_data, min_positive_conc, weights=None, loss='linear', f_scale=0.1):
        try:
            sigma = 1.0 / np.sqrt(weights + 1e-9) if weights is not None else None
            p0 =[min(y_data), max(y_data) - min(y_data), np.median(x_data[x_data > 0] if np.any(x_data > 0) else x_data), 1.0]
            max_exp_conc = max(self.conc)
            bounds = ([min(y_data) * 0.8, 1e-9, min_positive_conc * 2.0, 0.5],[max(y_data), max(y_data) * 2.0, max_exp_conc, 5.0])
            
            params_reparam, _ = curve_fit(self._four_parameter_logistic_reparam, x_data, y_data, 
                                          p0=p0, bounds=bounds, sigma=sigma, loss=loss, f_scale=f_scale,
                                          maxfev=100000, absolute_sigma=True if sigma is not None else False)
            
            bottom, delta, ec50, hill_slope = params_reparam
            top = bottom + delta
            params =[bottom, top, ec50, hill_slope]
            y_pred = self.four_parameter_logistic(x_data, *params)
            
            if weights is not None and loss == 'linear':
                r_squared = self.calc_weighted_r2(y_data, y_pred, weights)
            else:
                implicit_w = self.get_implicit_weights(y_data, y_pred, loss, f_scale)
                r_squared = self.calc_weighted_r2(y_data, y_pred, implicit_w)
                
            return params, r_squared
        except Exception:
            return None, -1

    def fit_four_pl_curve(self, valid_points_df, error_threshold=0.2, reg_method='RGS (Recommended)', **kwargs):
        results =[]
        total_proteins = len(valid_points_df)
        
        for idx, row in valid_points_df.iterrows():
            protein_id, gene_symbol = row['ID'], row['Gene']
            x_values, y_values, error_values = row['x_values'], row['y_values'], row['error_values']
            if len(x_values) < 4: continue

            y_norm, norm_factor, y_min, y_max = self.normalize_protein_data(y_values)
            error_norm =[e / norm_factor if norm_factor > 0 and e is not None else 0 for e in error_values]
            
            all_data_points =[{'x': x, 'y_norm': y_n} for x, y_n, e_n in zip(x_values, y_norm, error_norm) if e_n <= error_threshold]
            if len(all_data_points) < 5: 
                continue
            
            x_data = np.array([p['x'] for p in all_data_points])
            y_data = np.array([p['y_norm'] for p in all_data_points])
            
            positive_concs = x_data[x_data > 0]
            min_positive_conc = np.min(positive_concs) if positive_concs.size > 0 else 1e-9

            try:
                if reg_method == 'RGS (Recommended)':
                    _, r2_baseline = self._fit_single_curve(x_data, y_data, min_positive_conc, loss='linear')
                    if r2_baseline >= 0:
                        rgs_scores =[]
                        for i in range(len(x_data)):
                            x_temp = np.delete(x_data, i)
                            y_temp = np.delete(y_data, i)
                            _, r2_i = self._fit_single_curve(x_temp, y_temp, min_positive_conc, loss='linear')
                            rgs_scores.append(max(0, r2_i - r2_baseline))
                        
                        rgs_scores = np.array(rgs_scores)
                        outliers = np.where(rgs_scores >= 0.1)[0]
                        weights = np.ones_like(rgs_scores)
                        
                        if len(outliers) == 1:
                            self.log(f"Info for {gene_symbol}: RGS isolated one strong outlier. Penalty applied.")
                            weights[outliers[0]] = 0
                        else:
                            if len(outliers) > 1:
                                self.log(f"Info for {gene_symbol}: Detected multiple problematic points. Applying RGS soft weighting.")
                            weights = np.exp(-10.0 * rgs_scores)

                        if np.sum(weights > 1e-6) < 4:
                            self.log(f"Warning for {gene_symbol}: Weighting rejected too many points. Reverting to baseline.")
                            final_params, final_r_squared = self._fit_single_curve(x_data, y_data, min_positive_conc, loss='linear')
                        else:
                            final_params, final_r_squared = self._fit_single_curve(x_data, y_data, min_positive_conc, weights=weights, loss='linear')
                    else:
                        final_params, final_r_squared = None, -1

                elif reg_method == 'Standard OLS':
                    final_params, final_r_squared = self._fit_single_curve(x_data, y_data, min_positive_conc, loss='linear')
                
                elif reg_method == 'L1-Norm (LAD)':
                    final_params, final_r_squared = self._fit_single_curve(x_data, y_data, min_positive_conc, loss='soft_l1', f_scale=0.1)

                elif reg_method == 'Huber Robust':
                    final_params, final_r_squared = self._fit_single_curve(x_data, y_data, min_positive_conc, loss='huber', f_scale=0.1)
                
                elif reg_method == 'Least Trimmed Squares (LTS)':
                    best_ssr = np.inf
                    best_params = None
                    best_idx =[]
                    for subset in itertools.combinations(range(len(x_data)), 5):
                        subset_idx = list(subset)
                        x_sub = x_data[subset_idx]
                        y_sub = y_data[subset_idx]
                        p, _ = self._fit_single_curve(x_sub, y_sub, min_positive_conc, loss='linear')
                        if p is not None:
                            y_pred = self.four_parameter_logistic(x_sub, *p)
                            ssr = np.sum((y_sub - y_pred)**2) 
                            if ssr < best_ssr:
                                best_ssr = ssr
                                best_params = p
                                best_idx = subset_idx
                    
                    final_params = best_params
                    final_r_squared = self.calc_subset_r2(x_data, y_data, best_params, best_idx)

                if final_params is not None:
                    norm_bottom, norm_top, ec50, hill_slope = final_params
                    if norm_top < norm_bottom:
                        self.log(f"Info for {gene_symbol}: Fit discarded, inverted curve (Top < Bottom).")
                        continue
                        
                    min_x_val, max_x_val = np.min(x_data), np.max(x_data)
                    pred_y_at_min_x = self.four_parameter_logistic(min_x_val, *final_params)
                    pred_y_at_max_x = self.four_parameter_logistic(max_x_val, *final_params)
                    
                    if (pred_y_at_min_x - pred_y_at_max_x) < 0.30:
                        self.log(f"Info for {gene_symbol}: Fit discarded, insufficient response ({pred_y_at_min_x - pred_y_at_max_x:.2f}).")
                        continue

                    final_bottom = norm_bottom * norm_factor
                    final_top = norm_top * norm_factor
                    
                    results.append({
                        'ID': protein_id, 'Gene': gene_symbol,
                        'x_values': x_values, 'y_values': y_values, 'y_values_norm': y_norm,
                        'error_values': error_values, 'error_values_norm': error_norm,
                        'bottom': final_bottom, 'top': final_top, 
                        'ec50': ec50, 'hill_slope': hill_slope,
                        'r_squared': final_r_squared, 'num_points': len(x_data), 
                        'y_min': y_min, 'y_max': y_max
                    })
            except Exception as e:
                self.log(f"Regression failed for {gene_symbol} ({protein_id}): {str(e)}")

            self.update_progress(int((idx + 1) / total_proteins * 100))
        
        return pd.DataFrame(results)

    def plot_fit_results(self, output_dir, fit_results_df, min_r2=0.7):
        os.makedirs(output_dir, exist_ok=True)
        origin_dir = os.path.join(output_dir, "Origin_Export")
        os.makedirs(origin_dir, exist_ok=True)

        high_quality_df = fit_results_df[round(fit_results_df['r_squared'],2) >= min_r2]
        total_plots = len(high_quality_df)
        if total_plots == 0:
            self.log("No plots to generate based on R-squared filter.")
            return

        scatter_cols = {}
        smooth_cols = {}

        for idx, (_, row) in enumerate(high_quality_df.iterrows()):
            gene_symbol = row['Gene']
            x_values = np.array(row['x_values'])
            y_norm_plot = np.array(row['y_values_norm'])
            error_norm_plot = np.array(row['error_values_norm'])
            ec50, r_squared = row['ec50'], row['r_squared']
            y_max = row['y_max']
            
            fit_bottom_norm = row['bottom'] / y_max if y_max > 0 else 0.5
            fit_top_norm = row['top'] / y_max if y_max > 0 else 0.5
            
            positive_concs = [c for c in self.conc if c > 0]
            if not positive_concs:
                continue
            min_pos_conc = min(positive_concs)
            
            x_plot = np.array(x_values, dtype=float)
            if x_plot.size == 0: continue
            
            if 0 in x_plot:
                x_plot[x_plot == 0] = min_pos_conc / 10.0
            
            plt.figure(figsize=(8, 6))
            min_plot_x = min(x_plot) if x_plot.size > 0 else min_pos_conc / 10.0
            if min_plot_x <= 0: min_plot_x = min_pos_conc / 10.0

            x_smooth = np.logspace(np.log10(min_plot_x), np.log10(max(self.conc)), 100)
            y_smooth = self.four_parameter_logistic(x_smooth, fit_bottom_norm, fit_top_norm, ec50, row['hill_slope'])
            
            safe_gene_name = "".join(c for c in str(gene_symbol) if c.isalnum() or c in (' ', '.', '_')).rstrip()
            scatter_cols[f"{safe_gene_name}_Conc_nM"] = x_plot
            scatter_cols[f"{safe_gene_name}_NormResponse"] = y_norm_plot
            scatter_cols[f"{safe_gene_name}_NormError"] = error_norm_plot
            smooth_cols[f"{safe_gene_name}_SmoothConc"] = x_smooth
            smooth_cols[f"{safe_gene_name}_SmoothFit"] = y_smooth

            plt.errorbar(x_plot, y_norm_plot, yerr=error_norm_plot, fmt='o', capsize=5, label='Data Points', color='royalblue')
            plt.plot(x_smooth, y_smooth, color='tomato', linewidth=3, label='Fitted Curve')
            
            ec50_y = self.four_parameter_logistic(ec50, fit_bottom_norm, fit_top_norm, ec50, row['hill_slope'])
            plt.plot(ec50, ec50_y, color='gold', marker='o', markersize=10, label=f'EC50={ec50:.2f} nM')
            
            plt.xscale('log')
            plt.xlabel('Concentration (nM)')
            plt.ylabel('Normalized Response')
            plt.title(f'{gene_symbol}\nEC50={ec50:.2f} nM, R²={r_squared:.2f}')
            
            plt.legend(fontsize=16, loc='best')
            plt.tick_params(axis='both', which='major', labelsize=20)
            
            plt.savefig(os.path.join(output_dir, f'{safe_gene_name}_dose_response.png'), dpi=600, bbox_inches='tight')
            plt.close()
            
            self.update_progress(int((idx + 1) / total_plots * 100))

        try:
            scatter_df = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in scatter_cols.items()]))
            smooth_df = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in smooth_cols.items()]))
            scatter_df.to_csv(os.path.join(origin_dir, "DoseResponse_Scatter_Data.csv"), index=False)
            smooth_df.to_csv(os.path.join(origin_dir, "DoseResponse_Fitted_Curves.csv"), index=False)
            self.log(f"Exported raw plot data for Origin to: {origin_dir}")
        except Exception as e:
            self.log(f"Warning: Failed to export Origin CSV data: {e}")
    
    def run_analysis(self, output_dir, error_threshold=0.2, min_r2=0.7, reg_method='RGS (Recommended)', **kwargs):
        start_time = time.time()
        self.log("Step 1: Calculating mean, SD, and CV with outlier removal...")
        mean_df, sd_df, cv_df = self.process_data()
        
        self.log("Step 2: Filtering valid data points...")
        valid_points_df = self.get_valid_points(mean_df, sd_df, cv_df)
        
        self.log(f"Step 3: Fitting curves using {reg_method}...")
        fit_results_df = self.fit_four_pl_curve(valid_points_df, error_threshold, reg_method=reg_method)
        self.fit_results_df = fit_results_df.copy()

        if self.fit_results_df is not None and not self.fit_results_df.empty:
            self.fit_results_df.to_csv(os.path.join(output_dir, "protein_fit_results.csv"), index=False)
        
        self.log(f"Step 4: Filtering high-quality results (R² >= {min_r2})...")
        if self.fit_results_df is not None and not self.fit_results_df.empty:
            high_quality_df = self.fit_results_df[round(self.fit_results_df['r_squared'],2) >= min_r2]
        else:
            high_quality_df = pd.DataFrame()
        
        ec50_df = high_quality_df[['ID', 'Gene', 'ec50', 'r_squared', 'num_points']].sort_values(by='ec50') if not high_quality_df.empty else pd.DataFrame()
        
        if not ec50_df.empty:
            ec50_df.to_csv(os.path.join(output_dir, "high_quality_ec50.csv"), index=False)
        
        self.log(f"Analysis complete. Found {len(ec50_df)} high-quality proteins.")
        self.log(f"Total time: {time.time() - start_time:.2f} seconds.")
        return ec50_df

    def plot_curves_for_overlap(self, overlap_ids, output_dir, min_r2=0.7):
        if self.fit_results_df is None:
            self.log("Error: No fit results available. Please run analysis first.")
            return
        
        overlap_df = self.fit_results_df[self.fit_results_df['ID'].isin(overlap_ids)]
        if overlap_df.empty:
            self.log("No overlapping proteins found in the fit results to plot.")
            return
            
        self.log(f"Plotting dose-response curves for {len(overlap_df)} overlapping proteins...")
        self.plot_fit_results(output_dir, overlap_df, min_r2) 
        
class DifferentialAnalyzer:
    def __init__(self):
        self.replicates = 0
        self.control_first = True
        self.results_df = None
        self.significant_df = None
        self.log_callback = None
        self.progress_callback = None
        
    def set_log_callback(self, callback): self.log_callback = callback
    def set_progress_callback(self, callback): self.progress_callback = callback
    def log(self, message):
        if self.log_callback: self.log_callback(message)
        else: print(message)
    def update_progress(self, value, max_value=100):
        if self.progress_callback: self.progress_callback(value, max_value)
    
    def load_data(self, file_path, replicates, filter_ig=True, normalization_method='TIC'):
        try:
            self.replicates = int(replicates)
            id_col, gene_symbol_col, data_cols = DataProcessor.load_tsv_data(file_path, num_data_columns=2 * self.replicates, normalization_method=normalization_method)

            if filter_ig:
                id_col, gene_symbol_col, data_cols, filtered_count = DataProcessor.filter_immunoglobulins(id_col, gene_symbol_col, data_cols)
                self.log(f"Filtered out {filtered_count} immunoglobulin proteins.")
            
            control_cols = data_cols.columns[:self.replicates] if self.control_first else data_cols.columns[self.replicates:]
            treatment_cols = data_cols.columns[self.replicates:] if self.control_first else data_cols.columns[:self.replicates]
            
            valid_mask = DataProcessor.filter_valid_data(data_cols, self.replicates, max_nan_allowed=1, max_cv=30)
            
            self.control_data = data_cols.loc[valid_mask, control_cols].reset_index(drop=True)
            self.treatment_data = data_cols.loc[valid_mask, treatment_cols].reset_index(drop=True)
            self.id_col = id_col[valid_mask].reset_index(drop=True) 
            self.gene_symbol_col = gene_symbol_col[valid_mask].reset_index(drop=True) 

            self.log(f"After filtering, {len(self.id_col)} proteins remain for analysis.")
            return True
        except Exception as e:
            self.log(f"Data loading failed: {str(e)}")
            return False
    
    def calculate_fold_change(self, transform='log2', test_method='t-test', correction_method='fdr_bh'):
        self.log("Calculating fold change and p-values...")
        results =[]
        total_genes = len(self.id_col)
        
        for i in range(total_genes):
            control_vals = self.control_data.iloc[i].dropna().values
            treatment_vals = self.treatment_data.iloc[i].dropna().values
            
            if len(control_vals) < 2 or len(treatment_vals) < 2: continue

            control_mean_raw = np.mean(control_vals)
            treatment_mean_raw = np.mean(treatment_vals)
            
            if transform == 'log2':
                control_vals = np.log2(control_vals + 1e-9)
                treatment_vals = np.log2(treatment_vals + 1e-9)
            elif transform == 'log10':
                control_vals = np.log10(control_vals + 1e-9)
                treatment_vals = np.log10(treatment_vals + 1e-9)
            
            control_mean = np.mean(control_vals)
            treatment_mean = np.mean(treatment_vals)

            if transform in['log2', 'log10']:
                log2fc = treatment_mean - control_mean if transform == 'log2' else (treatment_mean - control_mean) / np.log10(2)
            else:
                log2fc = np.log2(treatment_mean / control_mean) if control_mean > 0 and treatment_mean > 0 else np.nan

            p_value = np.nan
            if test_method == 't-test':
                _, p_value = stats.ttest_ind(treatment_vals, control_vals, equal_var=True)
            elif test_method == 'welch':
                _, p_value = stats.ttest_ind(treatment_vals, control_vals, equal_var=False)
            elif test_method == 'mannwhitney':
                if len(treatment_vals) > 0 and len(control_vals) > 0:
                    _, p_value = stats.mannwhitneyu(treatment_vals, control_vals, alternative='two-sided')

            results.append({
                'ID': self.id_col.iloc[i], 
                'Gene': self.gene_symbol_col.iloc[i],
                'Control_Mean': control_mean_raw, 'Treatment_Mean': treatment_mean_raw,
                'log2FC': log2fc, 'p_value': p_value, '-log10_pvalue': -np.log10(p_value) if p_value > 0 else np.nan
            })
            self.update_progress(int((i+1)/total_genes*100))
            
        results_df = pd.DataFrame(results).dropna(subset=['p_value'])
        
        if correction_method and correction_method != 'None' and not results_df.empty:
            p_values_to_correct = results_df['p_value'].dropna()
            if not p_values_to_correct.empty:
                _, pvals_corrected, _, _ = multipletests(p_values_to_correct, alpha=0.05, method=correction_method)
                results_df.loc[p_values_to_correct.index, 'p_value_corrected'] = pvals_corrected
                results_df['-log10_pvalue_corrected'] = -np.log10(results_df['p_value_corrected'].replace(0, 1e-300))
        
        self.results_df = results_df
        return self.results_df
    
    def filter_significant_proteins(self, results_df, fc_threshold=1.5, p_threshold=0.05, use_corrected=True):
        self.log(f"Filtering significant proteins: |FC| > {fc_threshold}, p < {p_threshold}")
        p_col = 'p_value_corrected' if use_corrected and 'p_value_corrected' in results_df.columns else 'p_value'
        
        fc_condition = results_df['log2FC'].abs() >= np.log2(fc_threshold)
        p_condition = results_df[p_col] < p_threshold
        
        self.significant_df = results_df[fc_condition & p_condition].copy()
        self.significant_df['Direction'] = np.where(self.significant_df['log2FC'] > 0, 'Up', 'Down')
        self.significant_df = self.significant_df.sort_values(by=p_col)
        
        self.log(f"Found {len(self.significant_df)} significant proteins.")
        return self.significant_df
    
    def plot_volcano(self, results_df, overlap_ids=None, fc_threshold=1.5, p_threshold=0.05, output_dir=None, use_corrected=True):
        self.log("Plotting volcano plot...")
        p_col = 'p_value_corrected' if use_corrected and 'p_value_corrected' in results_df.columns else 'p_value'
        logp_col = f'-log10_pvalue_corrected' if p_col == 'p_value_corrected' else '-log10_pvalue'
        
        if logp_col not in results_df.columns:
             results_df[logp_col] = -np.log10(results_df[p_col].replace(0, 1e-300))

        fc_cutoff, p_cutoff = np.log2(fc_threshold), -np.log10(p_threshold)
        valid_df = results_df.dropna(subset=['log2FC', logp_col]).copy()
        
        valid_df['color'] = 'grey'
        valid_df.loc[(valid_df['log2FC'] > fc_cutoff) & (valid_df[logp_col] > p_cutoff), 'color'] = 'tomato'

        plt.figure(figsize=(10, 8))
        plt.scatter(valid_df['log2FC'], valid_df[logp_col], c=valid_df['color'], alpha=0.6, s=40)

        if overlap_ids:
            overlap_df = valid_df[valid_df['ID'].isin(overlap_ids)]
            if not overlap_df.empty:
                plt.scatter(overlap_df['log2FC'], overlap_df[logp_col], marker='*', c='gold', edgecolor='black', s=500, alpha=1.0, label='Overlap Proteins', zorder=5)
                texts = [plt.text(row['log2FC'], row[logp_col], row.get('Gene', str(row['ID'])), fontsize=16, fontweight='bold', zorder=6) for _, row in overlap_df.iterrows()]
                try:
                    adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black', lw=0.5))
                except Exception as e:
                    self.log(f"Warning: adjust_text failed. Error: {e}")

        plt.axvline(x=fc_cutoff, color='black', linestyle='--', linewidth=2)
        plt.axhline(y=p_cutoff, color='black', linestyle='--', linewidth=2)
        
        plt.xlabel('log$_2$FC', fontsize=35)
        plt.ylabel('-log$_{10}$p-value', fontsize=35)
        plt.title('Volcano Plot')
        
        plt.legend(handles=[plt.Line2D([0], [0], marker='o', color='w', label='Up-regulated', markerfacecolor='tomato', markersize=12),
                           plt.Line2D([0], [0], marker='o', color='w', label='Not Significant', markerfacecolor='grey', markersize=12),
                           plt.Line2D([0], [0], marker='*', color='w', label='Overlap', markerfacecolor='gold', markeredgecolor='black', markersize=14)],
                   fontsize=16, loc='best')
        
        if output_dir:
            origin_dir = os.path.join(output_dir, "Origin_Export")
            os.makedirs(origin_dir, exist_ok=True)
            export_df = valid_df[['ID', 'Gene', 'log2FC', logp_col, 'color']].copy()
            export_df['Category'] = 'Not Significant'
            export_df.loc[export_df['color'] == 'tomato', 'Category'] = 'Up-regulated (Target Candidate)'
            if overlap_ids:
                export_df.loc[export_df['ID'].isin(overlap_ids), 'Category'] = 'Overlap (High Confidence)'
            export_df = export_df.drop(columns=['color'])
            export_df.to_csv(os.path.join(origin_dir, "Volcano_Plot_Data.csv"), index=False)
            self.log(f"Exported Volcano plot data for Origin to: {origin_dir}")

            output_path = os.path.join(output_dir, "volcano_plot.png")
            plt.savefig(output_path, dpi=600, bbox_inches='tight')
            plt.close()
            self.log(f"Volcano plot saved to: {output_path}")
        else:
            plt.show()
    
    @classmethod
    def plot_venn(cls, set1, set2, output_dir=None, set1_label="Dose-Response", set2_label="Differential", overlap_ids=None):
        plt.figure(figsize=(5, 5))
        v = venn2([set1, set2], (set1_label, set2_label))
        if v.get_patch_by_id('10'): v.get_patch_by_id('10').set_color('tomato')
        if v.get_patch_by_id('01'): v.get_patch_by_id('01').set_color('royalblue')
        if v.get_patch_by_id('11'): v.get_patch_by_id('11').set_color('gold')
        
        for text in v.subset_labels:
            if text:
                text.set_fontsize(20)
                text.set_fontweight('bold')

        c = venn2_circles([set1, set2], linestyle='dashed')
        
        label1 = v.set_labels[0]
        label2 = v.set_labels[1]
        if label1:
            pos1 = label1.get_position()
            label1.set_position((pos1[0]+0.35, pos1[1] + 1.05)) 
            label1.set_verticalalignment('bottom') 
            label1.set_fontsize(20)
            label1.set_fontweight('bold')
        if label2:
            pos2 = label2.get_position()
            label2.set_position((pos2[0]-0.2, pos2[1])) 
            label2.set_verticalalignment('top') 
            label2.set_fontsize(20)
            label2.set_fontweight('bold')

        if output_dir:
            output_path = os.path.join(output_dir, "protein_overlap_venn.png")
            plt.savefig(output_path, dpi=600, bbox_inches='tight')
            plt.close()

            if overlap_ids is not None:
                origin_dir = os.path.join(output_dir, "Origin_Export")
                os.makedirs(origin_dir, exist_ok=True)
                only_dr = set1 - set2
                only_diff = set2 - set1
                venn_data = {
                    "Category":[f"Only in {set1_label}", f"Only in {set2_label}", "Overlap"],
                    "Count":[len(only_dr), len(only_diff), len(overlap_ids)],
                    "Protein_IDs":[";".join(only_dr), ";".join(only_diff), ";".join(overlap_ids)]
                }
                pd.DataFrame(venn_data).to_csv(os.path.join(origin_dir, "Venn_Diagram_Data.csv"), index=False)
        else:
            plt.show()
        
class AIAnalyzer:
    """Manages the AI chatbot and prompt generation for biological interpretation."""
    def __init__(self):
        self.chatbot = None
        self.log_callback = None
        
    def set_log_callback(self, callback): self.log_callback = callback
    def log(self, message):
        if self.log_callback: self.log_callback(message)
        else: print(message)
            
    def initialize_chatbot(self, model="qwen3:4b"):
        try:
            system_prompt = (
                "You are a senior bioinformatics scientist providing a formal analysis of interactome data. Your analysis MUST be structured, insightful, and strictly follow the provided Standard Operating Procedure (SOP).\n\n"
                "**SOP - PART 1: CORE PRINCIPLES**\n\n"
                "1.  **Prioritize by Data:** Analyze proteins in the order they are given (sorted by EC50). The proteins at the top of the list with low EC50 values are the most important.\n"
                "2.  **Affinity Defines Interpretation:**\n"
                "    *   For **strong interactors (EC50 < 100 nM)**, your analysis should be deep. Propose specific mechanistic hypotheses about direct binding.\n"
                "    *   For **weaker interactors (EC50 >= 100 nM)**, your analysis should be concise. Frame hypotheses around co-purification within a larger complex. Avoid generic, repetitive statements.\n"
                "3.  **Reporting Rules:** If a p-value is 0.0000, report it as **'< 0.0001'**. Use your internal knowledge to confirm the primary drug target; do not claim it's an unknown relationship.\n\n"
                "**SOP - PART 2: MANDATORY OUTPUT STRUCTURE**\n\n"
                "First, write a concise **Overall Summary**. Then, for **EVERY protein** provided, you MUST generate a detailed analysis using the following template. Do not add extra commentary or template markers.\n\n"
                "--- (Template Starts Here) ---\n"
                "**[Number]. [Gene Name]**\n"
                "   - **Binding Data:** EC50: [value], log2FC: [value], p-value: [value], R²:[value]\n"
                "   - **Data Interpretation:** A concise statement based on the EC50 value (e.g., 'Potent direct interactor', 'Moderate affinity interactor, likely a complex member', 'Weak interactor, likely a co-purified protein').\n\n"
                "   - **1. Profile and Known Relationship:** Summarize the protein's function and its known relationship to the bait molecule. For the primary target, state it clearly. For others, if no link is known, highlight it as a novel finding.\n"
                "   - **2. Mechanistic Hypothesis:** Based on the protein's function and its data, propose a *specific* hypothesis. For weaker interactors, connect their function to the primary target's known pathways. (e.g., 'ALDOC, a glycolytic enzyme, may be recruited to the HER2 signaling complex to fuel the high energetic demands of downstream pathways like PI3K/Akt.').\n"
                "   - **3. Potential Clinical Significance:** Evaluate its potential as a **Co-target** or a **Biomarker**. Justify your choice based on the hypothesis.\n\n"
                "   - **4. Validation Strategy:**\n"
                "      *   **For the known primary target:** State: '**Internal Quality Control:** The high-confidence identification of the primary target validates the experimental system's integrity and supports the reliability of other findings.'\n"
                "      *   **For other strong interactors (EC50 < 100 nM):** Recommend **SPR** to quantify direct binding kinetics.\n"
                "      *   **For weaker interactors (EC50 >= 100 nM):** Recommend **Co-Immunoprecipitation (Co-IP)** to confirm its presence in the bait's protein complex, followed by a functional assay (e.g., siRNA knockdown) if the hypothesis is compelling.\n\n"
                "--- (Template Ends Here) ---\n\n"
                "Finally, provide a concluding paragraph titled **Overall Conclusion and Future Directions**."
            )
            self.chatbot = OllamaChatbot(model=model, system_prompt=system_prompt)
            self.log(f"AI Analyzer initialized with model: {model}")
            return True
        except Exception as e:
            self.log(f"AI initialization failed: {str(e)}")
            return False

    def retrieve_and_save_protein_info(self, id_list, output_path):
        self.log(f"RAG Step A: Retrieving info for {len(id_list)} protein IDs...")
        base_url = "https://mygene.info/v3/query"
        all_retrieved_data = {}

        for protein_id in id_list:
            try:
                query_param = f"uniprot:{protein_id}"
                params = {'q': query_param, 'fields': 'all'}
                response = requests.get(base_url, params=params)
                response.raise_for_status()
                data = response.json()

                if data.get('hits') and len(data['hits']) > 0:
                    all_retrieved_data[protein_id] = data['hits'][0]
                else:
                    self.log(f"RAG: ID '{protein_id}' not found.")
                    all_retrieved_data[protein_id] = {'notfound': True}

            except requests.exceptions.RequestException as e:
                self.log(f"RAG: Request for ID '{protein_id}' failed: {e}")
                all_retrieved_data[protein_id] = {'error': str(e)}
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(all_retrieved_data, f, indent=4, ensure_ascii=False)
            self.log(f"RAG Step A successful: Saved context.")
            return True
        except Exception as e:
            self.log(f"RAG Step A failed: Error saving file: {e}")
            return False

    def process_saved_info(self, json_path):
        self.log(f"RAG Step B: Processing saved info from {json_path}")
        context_map = {}
        id_to_symbol_map = {}
        
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                saved_data = json.load(f)
        except Exception as e:
            self.log(f"RAG Step B failed: Could not read file. {e}")
            return {}, {}

        for protein_id, res in saved_data.items():
            if res.get('notfound') or res.get('error'):
                id_to_symbol_map[protein_id] = protein_id
                context_map[protein_id] = "No context retrieved."
                continue

            gene_symbol = res.get('symbol', protein_id)
            id_to_symbol_map[protein_id] = gene_symbol

            summary = res.get('summary', 'No summary available.')
            go_terms_raw = res.get('go', {}).get('BP',[])
            go_terms = [term['term'] for term in go_terms_raw[:5]] if isinstance(go_terms_raw, list) else ["N/A"]
            
            context_map[protein_id] = (
                f"- **Gene Symbol:** {gene_symbol}\n"
                f"- **Summary:** {summary}\n"
                f"- **UniProt ID:** {protein_id}\n"
                f"- **Gene Ontology (BP):** {', '.join(go_terms)}"
            )
        
        self.log("RAG Step B successful: Dictionaries created.")
        return context_map, id_to_symbol_map

    def generate_initial_analysis_prompt(self, dr_df, diff_df, overlap_ids, bait_molecule, experimental_system, output_dir=None):
        if dr_df is None or diff_df is None or not overlap_ids:
            return ""
        
        rag_json_path = os.path.join(output_dir, "rag_retrieved_context.json")
        retrieval_success = self.retrieve_and_save_protein_info(overlap_ids, rag_json_path)
        
        if not retrieval_success:
            context_map, id_to_symbol_map = {}, {pid: pid for pid in overlap_ids}
        else:
            context_map, id_to_symbol_map = self.process_saved_info(rag_json_path)

        self.log("Starting final data processing and prompt assembly...")
        p_col_name = 'p_value_corrected' if 'p_value_corrected' in diff_df.columns else 'p_value'
        
        dr_df['ID'] = dr_df['ID'].astype(str)
        diff_df['ID'] = diff_df['ID'].astype(str)
        
        overlap_dr = dr_df[dr_df['ID'].isin(overlap_ids)]
        overlap_diff = diff_df[diff_df['ID'].isin(overlap_ids)]
        
        if overlap_dr.empty or overlap_diff.empty:
            return ""
            
        analysis_df = pd.merge(overlap_dr, overlap_diff, on='ID', how='inner')
        if analysis_df.empty:
            return ""
            
        analysis_df = analysis_df.sort_values(by='ec50')
        analysis_df['Gene'] = analysis_df['ID'].map(id_to_symbol_map)
        analysis_df = analysis_df.rename(columns={p_col_name: 'p_value'})
        
        final_cols =['Gene', 'ec50', 'log2FC', 'p_value', 'r_squared', 'ID']
        analysis_df = analysis_df.reindex(columns=final_cols)
        
        data_table = analysis_df[['Gene', 'ec50', 'log2FC', 'p_value', 'r_squared']].to_markdown(index=False, floatfmt=".4f")
        
        context_str = ""
        for _, row in analysis_df.iterrows():
            protein_id = str(row['ID']) 
            gene_symbol = row['Gene']
            context_str += f"\n**Gene: {gene_symbol} (ID: {protein_id})**\n{context_map.get(protein_id, 'No context retrieved.')}\n"

        prompt = (
            f"Please perform a comprehensive biochemical analysis of a proteomics study designed to identify the interactome of a specific bait molecule.\n\n"
            f"**Experiment Background:**\n"
            f"- **Bait Molecule:** {bait_molecule}\n"
            f"- **Experimental System:** {experimental_system}\n\n"
            "------------------------------\n"
            "**1. Experimental Data:**\n"
            "  A. **AP-MS:** 'log2FC' represents the log2 fold change in enrichment.\n"
            "  B. **Competitive Binding Assay:** 'EC50' indicates the binding affinity.\n\n"
            f"The {len(analysis_df)} proteins below are the key interactors:\n"
            f"{data_table}\n\n"
            "------------------------------\n"
            "**2. Retrieved Biological Context:**\n"
            f"{context_str}\n"
            "------------------------------\n\n"
            "**Your Task:**\n"
            f"Based on the binding data and retrieved biological context, propose hypotheses about the function of the **{bait_molecule}**. Focus on why these specific proteins are binding, what complexes form, and how this relates to known biological effects."
        )

        with open(os.path.join(output_dir, "prompt.txt"), 'w') as file:
            file.write(prompt)
        
        return prompt
    
    def start_analysis_thread(self, prompt, stream_callback, done_callback):
        if not self.chatbot:
            self.log("Chatbot not initialized.")
            done_callback()
            return
        self.chatbot.generate_async_stream(prompt, stream_callback, done_callback)

    def send_message_thread(self, text, stream_callback, done_callback):
        if not self.chatbot:
            self.log("Chatbot not initialized.")
            done_callback()
            return
        self.chatbot.generate_async_stream(text, stream_callback, done_callback)
        
    def stop_ai(self):
        if self.chatbot:
            self.chatbot.stop_generation()
