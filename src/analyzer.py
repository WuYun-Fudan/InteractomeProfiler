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
from matplotlib_venn import venn2
from statsmodels.stats.multitest import multipletests
from adjustText import adjust_text 
from sklearn.preprocessing import quantile_transform
import requests
import json
import warnings

# Correctly imports from the ollama.py file in the same directory.
from ollama import OllamaChatbot

# Suppress specific runtime warnings for cleaner output
warnings.filterwarnings('ignore', category=RuntimeWarning)

# --- Global Matplotlib Drawing Parameters ---
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['figure.titlesize'] = 20
plt.rcParams['axes.titlesize'] = 30
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 300

class DataProcessor:
    """A collection of static methods for common data processing tasks."""
    @staticmethod
    def calculate_mean(row):
        """Calculate mean, ignoring NaN values. Requires at least 2 valid points."""
        valid_values = row.dropna()
        return valid_values.mean() if len(valid_values) >= 2 else np.nan
    
    @staticmethod
    def calculate_sd(row):
        """Calculate standard deviation, ignoring NaN values. Requires at least 2 valid points."""
        valid_values = row.dropna()
        return valid_values.std(ddof=1) if len(valid_values) >= 2 else np.nan
    
    @staticmethod
    def calculate_cv(row):
        """Calculate coefficient of variation (%), ignoring NaN values."""
        valid_values = row.dropna()
        if len(valid_values) < 2:
            return np.nan
        mean = valid_values.mean()
        if mean == 0:
            return np.nan
        return (valid_values.std(ddof=1) / mean) * 100
    
    @staticmethod
    def load_tsv_data(file_path, id_col_name="PG.ProteinAccessions", gene_symbol_col_name="PG.Genes", num_data_columns=None, normalization_method='TIC'):
        """
        Loads TSV data, using Protein Accessions as the primary ID.
        It also loads Gene Symbols for filtering or annotation purposes.
        Normalization methods: 'None', 'TIC' (Total Ion Current), 'Quantile'.
        """
        df = pd.read_table(file_path, header=0, index_col=None)
        
        # Use Protein Accession as the main identifier
        id_col = df[id_col_name]
        # Load gene symbols for filtering purposes
        gene_symbol_col = df[gene_symbol_col_name]
        
        data_cols = df.iloc[:, -num_data_columns:] if num_data_columns and num_data_columns > 0 else df.drop(columns=[id_col_name, gene_symbol_col_name])
        data_cols = data_cols.apply(pd.to_numeric, errors='coerce')
        
        if normalization_method == 'TIC':
            col_sums = data_cols.sum(skipna=True)
            col_sums[col_sums == 0] = 1 # Avoid division by zero
            data_cols = data_cols / col_sums
        elif normalization_method == 'Quantile':
            data_filled = data_cols.fillna(0)
            data_normalized = pd.DataFrame(
                quantile_transform(data_filled, output_distribution='normal', n_quantiles=min(len(data_filled), 1000)),
                columns=data_cols.columns, index=data_cols.index
            )
            data_normalized[data_cols.isna()] = np.nan
            data_cols = data_normalized
        elif normalization_method != 'None':
            raise ValueError(f"Unknown normalization method: {normalization_method}")
            
        # Return both the primary ID column and the gene symbol column
        return id_col, gene_symbol_col, data_cols

    @staticmethod
    def filter_immunoglobulins(id_col, gene_symbol_col, data_cols):
        """Filters out immunoglobulin-related proteins based on gene symbols."""
        ig_prefixes = ('IG', 'IGH', 'IGK', 'IGL', 'IGJ', 'IGV', 'IGHD', 'IGHJ', 'IGHV', 'IGKC', 'IGLC', 'IGHA', 'IGHE', 'IGHG')
        mask = gene_symbol_col.astype(str).str.upper().apply(lambda x: x.startswith(ig_prefixes))
        # Apply the mask to all three dataframes
        return id_col[~mask], gene_symbol_col[~mask], data_cols[~mask], mask.sum()

    @staticmethod
    def filter_valid_data(data_df, replicates_per_condition, max_nan_allowed=1, max_cv=30):
        """
        Filters data based on NaN count and CV within each condition.
        - Removes proteins with more than 'max_nan_allowed' NaNs in any condition.
        - Removes proteins with CV > 'max_cv' in any condition.
        """
        num_conditions = data_df.shape[1] // replicates_per_condition
        valid_mask = pd.Series([True] * len(data_df), index=data_df.index)
        
        for i in range(num_conditions):
            start_col, end_col = i * replicates_per_condition, (i + 1) * replicates_per_condition
            cond_data = data_df.iloc[:, start_col:end_col]
            
            nan_count = cond_data.isna().sum(axis=1)
            cv = cond_data.apply(DataProcessor.calculate_cv, axis=1)
            
            # A condition is invalid if it has too many NaNs or too high CV.
            # We keep rows where all conditions are valid.
            valid_mask &= (nan_count <= max_nan_allowed) & ((cv <= max_cv) | cv.isna())
        
        return valid_mask

class DoseResponseAnalyzer:
    """Performs dose-response analysis, including 4PL curve fitting."""
    def __init__(self):
        self.conc = []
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
        self.conc = [float(c.strip()) for c in conc.split(",")]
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
        """Calculates mean, SD, and CV for each concentration."""
        mean_df = pd.DataFrame({'ID': self.id_col, 'Gene': self.gene_symbol_col})
        sd_df = pd.DataFrame({'ID': self.id_col})
        cv_df = pd.DataFrame({'ID': self.id_col})
        
        total_steps = len(self.conc)
        for i, conc_val in enumerate(self.conc):
            cols = self.data_cols.columns[i*self.repetition:(i+1)*self.repetition]
            cond_data = self.data_cols[cols]
            
            mean_df[f"Cond_{conc_val}"] = cond_data.apply(DataProcessor.calculate_mean, axis=1)
            sd_df[f"Cond_{conc_val}"] = cond_data.apply(DataProcessor.calculate_sd, axis=1)
            cv_df[f"Cond_{conc_val}"] = cond_data.apply(DataProcessor.calculate_cv, axis=1)
            self.update_progress(int((i + 1) / total_steps * 100))
            
        return mean_df, sd_df, cv_df
    
    def get_valid_points(self, mean_df, sd_df, cv_df):
        """Filters points for curve fitting based on validity (not NaN and low CV)."""
        valid_points = []
        for i in range(len(mean_df)):
            protein_id = mean_df.iloc[i]['ID']
            gene_symbol = mean_df.iloc[i]['Gene']
            valid_x, valid_y, valid_error = [], [], []
            
            for j, conc_val in enumerate(self.conc):
                mean_val = mean_df.iloc[i, j + 2] 
                sd_val = sd_df.iloc[i, j + 1]
                cv_val = cv_df.iloc[i, j + 1]
                
                if pd.notna(mean_val) and (pd.isna(cv_val) or cv_val <= 30):
                    valid_x.append(conc_val)
                    valid_y.append(mean_val)
                    valid_error.append(sd_val)

            valid_points.append({'ID': protein_id, 'Gene': gene_symbol, 'x_values': valid_x, 'y_values': valid_y, 'error_values': valid_error})
        return pd.DataFrame(valid_points)
    
    def four_parameter_logistic(self, x, bottom, top, ec50, hill_slope):
        """The 4PL function."""
        return bottom + (top - bottom) / (1 + (x / ec50)**hill_slope)
    
    def normalize_protein_data(self, y_values):
        """Normalizes response data to a 0-1 range for stable fitting."""
        if not y_values: return [], 0, 0, 0
        y_min, y_max = min(y_values), max(y_values)
        range_val = y_max - y_min
        if range_val == 0:
            return [0.5] * len(y_values), 1, y_min, y_max
        return [(y - y_min) / range_val for y in y_values], range_val, y_min, y_max
    
    def fit_four_pl_curve(self, valid_points_df, error_threshold=0.2):
        """Fits a 4PL curve to the data for each protein."""
        results = []
        total_proteins = len(valid_points_df)
        
        for idx, row in valid_points_df.iterrows():
            protein_id, gene_symbol, x_values, y_values, error_values = row['ID'], row['Gene'], row['x_values'], row['y_values'], row['error_values']
            if len(x_values) < 4: continue

            y_norm, norm_factor, y_min, y_max = self.normalize_protein_data(y_values)
            error_norm = [e / norm_factor if norm_factor > 0 and e is not None else 0 for e in error_values]
            
            filtered_x, filtered_y_norm, filtered_error_norm, filtered_y, filtered_error = [], [], [], [], []
            for x, y, e_norm, y_orig, e_orig in zip(x_values, y_norm, error_norm, y_values, error_values):
                if e_norm <= error_threshold:
                    filtered_x.append(x)
                    filtered_y_norm.append(y)
                    filtered_error_norm.append(e_norm)
                    filtered_y.append(y_orig)
                    filtered_error.append(e_orig)
            
            if len(filtered_x) < 4: continue
            
            try:
                p0 = [min(filtered_y_norm), max(filtered_y_norm), np.median(filtered_x), 1.0]
                bounds = ([0, 0.5, min(self.conc)/10, 0.1], [0.5, 1.0, max(self.conc)*10, 10])
                
                params, _ = curve_fit(self.four_parameter_logistic, filtered_x, filtered_y_norm, p0=p0, bounds=bounds, maxfev=1000000)
                
                residuals = np.array(filtered_y_norm) - self.four_parameter_logistic(np.array(filtered_x), *params)
                ss_res = np.sum(residuals**2)
                ss_tot = np.sum((np.array(filtered_y_norm) - np.mean(filtered_y_norm))**2)
                r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                
                results.append({
                    'ID': protein_id, 'Gene': gene_symbol,
                    'x_values': filtered_x, 'y_values': filtered_y, 'y_values_norm': filtered_y_norm,
                    'error_values': filtered_error, 'error_values_norm': filtered_error_norm,
                    'bottom': params[0], 'top': params[1], 'ec50': params[2], 'hill_slope': params[3],
                    'r_squared': r_squared, 'num_points': len(filtered_x), 'y_min': y_min, 'y_max': y_max
                })
            except Exception as e:
                self.log(f"Curve fitting failed for {gene_symbol} ({protein_id}): {str(e)}")
            
            self.update_progress(int((idx + 1) / total_proteins * 100))
        
        return pd.DataFrame(results)
    
    def plot_fit_results(self, fit_results_df, output_dir, min_r2=0.7):
        """Plots and saves dose-response curves for high-quality fits."""
        os.makedirs(output_dir, exist_ok=True)
        high_quality_df = fit_results_df[round(fit_results_df['r_squared'],2) >= min_r2]
        total_plots = len(high_quality_df)
        if total_plots == 0:
            self.log("No plots to generate based on R-squared filter.")
            return

        for idx, (_, row) in enumerate(high_quality_df.iterrows()):
            gene_symbol, x_values, y_norm, error_norm, ec50, r_squared = row['Gene'], np.array(row['x_values']), np.array(row['y_values_norm']), np.array(row['error_values_norm']), row['ec50'], row['r_squared']
            
            plt.figure(figsize=(8, 6))
            x_smooth = np.logspace(np.log10(min(self.conc)), np.log10(max(self.conc)), 100)
            y_smooth = self.four_parameter_logistic(x_smooth, row['bottom'], row['top'], row['ec50'], row['hill_slope'])
            
            plt.errorbar(x_values, y_norm, yerr=error_norm, fmt='o', capsize=5, label='Data Points', color='blue')
            plt.plot(x_smooth, y_smooth, 'r-', label='Fitted Curve')
            
            ec50_y = self.four_parameter_logistic(ec50, row['bottom'], row['top'], ec50, row['hill_slope'])
            plt.plot(ec50, ec50_y, 'go', markersize=8, label=f'EC50={ec50:.2f} nM')
            
            plt.xscale('log')
            plt.xlabel('Concentration (nM)')
            plt.ylabel('Normalized Response')
            plt.title(f'{gene_symbol}\nEC50={ec50:.2f} nM, R²={r_squared:.2f}')
            plt.legend()
            plt.grid(True, which="both", ls="--", alpha=0.3)
            plt.tick_params(axis='both', which='major', labelsize=10)
            
            safe_gene_name = "".join(c for c in gene_symbol if c.isalnum() or c in (' ', '.', '_')).rstrip()
            plt.savefig(os.path.join(output_dir, f'{safe_gene_name}_dose_response.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            self.update_progress(int((idx + 1) / total_plots * 100))
    
    def run_analysis(self, output_dir, error_threshold=0.2, min_r2=0.7):
        """Executes the full dose-response analysis workflow."""
        start_time = time.time()
        self.log("Step 1: Calculating mean, SD, and CV...")
        mean_df, sd_df, cv_df = self.process_data()
        
        self.log("Step 2: Filtering valid data points...")
        valid_points_df = self.get_valid_points(mean_df, sd_df, cv_df)
        
        self.log(f"Step 3: Fitting 4PL curves (Error Threshold: {error_threshold})...")
        fit_results_df = self.fit_four_pl_curve(valid_points_df, error_threshold)
        self.fit_results_df = fit_results_df.copy()

        if not self.fit_results_df.empty:
            # Save the full fit results for diagnostic purposes
            self.fit_results_df.to_csv(os.path.join(output_dir, "protein_fit_results.csv"), index=False)
        
        self.log(f"Step 4: Filtering high-quality results (R² >= {min_r2})...")
        high_quality_df = self.fit_results_df[round(self.fit_results_df['r_squared'],2) >= min_r2] if not self.fit_results_df.empty else pd.DataFrame()
        
        # Create the final, filtered, and sorted DataFrame for output
        ec50_df = high_quality_df[['ID', 'Gene', 'ec50', 'r_squared', 'num_points']].sort_values(by='ec50')
        
        # --- IMPROVEMENT ---
        # Save the final, sorted, high-quality results. This avoids saving the file twice.
        ec50_df.to_csv(os.path.join(output_dir, "high_quality_ec50.csv"), index=False)
        
        self.log(f"Analysis complete. Found {len(ec50_df)} high-quality proteins.")
        self.log(f"Total time: {time.time() - start_time:.2f} seconds. Results saved to: {output_dir}")
        return ec50_df

    def plot_curves_for_overlap(self, overlap_ids, output_dir, min_r2=0.7):
        """Plots dose-response curves specifically for a list of overlapping protein IDs."""
        if self.fit_results_df is None:
            self.log("Error: No fit results available. Please run analysis first.")
            return
        
        overlap_df = self.fit_results_df[self.fit_results_df['ID'].isin(overlap_ids)]
        if overlap_df.empty:
            self.log("No overlapping proteins found in the fit results to plot.")
            return
            
        self.log(f"Plotting dose-response curves for {len(overlap_df)} overlapping proteins...")
        self.plot_fit_results(overlap_df, output_dir, min_r2)
        
class DifferentialAnalyzer:
    """Performs differential expression analysis."""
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
        """Loads and preprocesses data for differential analysis."""
        try:
            self.replicates = int(replicates)
            self.log(f"Loading data from: {os.path.basename(file_path)}")
            
            # Now loads id_col, gene_symbol_col, and data_cols
            id_col, gene_symbol_col, data_cols = DataProcessor.load_tsv_data(file_path, num_data_columns=2 * self.replicates, normalization_method=normalization_method)
            self.log(f"Loaded {len(id_col)} total proteins.")
            self.log(f"Using normalization method: {normalization_method}")

            if filter_ig:
                # Pass all three to the filter function
                id_col, gene_symbol_col, data_cols, filtered_count = DataProcessor.filter_immunoglobulins(id_col, gene_symbol_col, data_cols)
                self.log(f"Filtered out {filtered_count} immunoglobulin proteins. {len(id_col)} remaining.")
            
            control_cols = data_cols.columns[:self.replicates] if self.control_first else data_cols.columns[self.replicates:]
            treatment_cols = data_cols.columns[self.replicates:] if self.control_first else data_cols.columns[:self.replicates]
            
            valid_mask = DataProcessor.filter_valid_data(data_cols, self.replicates, max_nan_allowed=1, max_cv=30)
            
            self.control_data = data_cols.loc[valid_mask, control_cols].reset_index(drop=True)
            self.treatment_data = data_cols.loc[valid_mask, treatment_cols].reset_index(drop=True)
            self.id_col = id_col[valid_mask].reset_index(drop=True) # Store ID column
            self.gene_symbol_col = gene_symbol_col[valid_mask].reset_index(drop=True) # Also store gene symbols

            self.log(f"After filtering for valid data (NaNs, CV), {len(self.id_col)} proteins remain for analysis.")
            return True
        except Exception as e:
            self.log(f"Data loading failed: {str(e)}")
            return False
    
    def calculate_fold_change(self, transform='log2', test_method='t-test', correction_method='fdr_bh'):
        """Calculates fold change, p-values, and corrected p-values."""
        self.log("Calculating fold change and p-values...")
        results = []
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

            if transform in ['log2', 'log10']:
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
                'Gene': self.gene_symbol_col.iloc[i], # Add Gene Symbol for easier interpretation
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
        """Filters for significantly differentially expressed proteins."""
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
        """Generates and saves a volcano plot, highlighting overlapping proteins by ID."""
        self.log("Plotting volcano plot...")
        p_col = 'p_value_corrected' if use_corrected and 'p_value_corrected' in results_df.columns else 'p_value'
        logp_col = f'-log10_pvalue_corrected' if p_col == 'p_value_corrected' else '-log10_pvalue'
        
        if logp_col not in results_df.columns:
             results_df[logp_col] = -np.log10(results_df[p_col].replace(0, 1e-300))

        fc_cutoff, p_cutoff = np.log2(fc_threshold), -np.log10(p_threshold)
        valid_df = results_df.dropna(subset=['log2FC', logp_col])
        
        valid_df['color'] = 'grey'
        valid_df.loc[(valid_df['log2FC'] > fc_cutoff) & (valid_df[logp_col] > p_cutoff), 'color'] = 'red'
        valid_df.loc[(valid_df['log2FC'] < -fc_cutoff) & (valid_df[logp_col] > p_cutoff), 'color'] = 'blue'

        plt.figure(figsize=(10, 8))
        plt.scatter(valid_df['log2FC'], valid_df[logp_col], c=valid_df['color'], alpha=0.6, s=20)

        if overlap_ids:
            overlap_df = valid_df[valid_df['ID'].isin(overlap_ids)]
            if not overlap_df.empty:
                plt.scatter(overlap_df['log2FC'], overlap_df[logp_col], c='gold', edgecolor='black', s=100, alpha=1.0, label='Overlap Proteins', zorder=5)
                # Label with Gene Symbol if available, otherwise ID
                texts = [plt.text(row['log2FC'], row[logp_col], row.get('Gene', row['ID']), fontsize=9, fontweight='bold', zorder=6) for _, row in overlap_df.iterrows()]
                try:
                    adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black', lw=0.5))
                except Exception as e:
                    self.log(f"Warning: adjust_text failed, labels may overlap. Error: {e}")

        plt.axvline(x=fc_cutoff, color='black', linestyle='--', linewidth=1)
        plt.axvline(x=-fc_cutoff, color='black', linestyle='--', linewidth=1)
        plt.axhline(y=p_cutoff, color='black', linestyle='--', linewidth=1)
        
        plt.xlabel('log2(Fold Change)')
        plt.ylabel(f'-log10({p_col})')
        plt.title('Volcano Plot')
        plt.legend(handles=[plt.Line2D([0], [0], marker='o', color='w', label='Up-regulated', markerfacecolor='red', markersize=10),
                           plt.Line2D([0], [0], marker='o', color='w', label='Down-regulated', markerfacecolor='blue', markersize=10),
                           plt.Line2D([0], [0], marker='o', color='w', label='Not Significant', markerfacecolor='grey', markersize=10),
                           plt.Line2D([0], [0], marker='o', color='w', label='Overlap', markerfacecolor='gold', markeredgecolor='black', markersize=10)])
        plt.grid(True, linestyle='--', alpha=0.3)
        
        if output_dir:
            output_path = os.path.join(output_dir, "volcano_plot.png")
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            self.log(f"Volcano plot saved to: {output_path}")
        else:
            plt.show()
    
    @staticmethod
    def plot_venn(set1, set2, set1_label="Dose-Response Proteins", set2_label="Differential Proteins", output_path=None):
        """Generates and saves a Venn diagram."""
        plt.figure(figsize=(8, 6))
        v = venn2([set1, set2], (set1_label, set2_label))
        if v.get_patch_by_id('10'): v.get_patch_by_id('10').set_color('skyblue')
        if v.get_patch_by_id('01'): v.get_patch_by_id('01').set_color('lightgreen')
        if v.get_patch_by_id('11'): v.get_patch_by_id('11').set_color('gold')
        plt.title("Protein Overlap Analysis", fontweight='bold')
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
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
            
    def initialize_chatbot(self, model="llama3"):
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
                "   - **Binding Data:** EC50: [value], log2FC: [value], p-value: [value], R²: [value]\n"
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
        """
        Retrieves biological context and saves the raw results to a JSON file.
        Returns True on success, False on failure.
        """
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
                    # Store the first hit, keyed by the original query ID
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
            self.log(f"RAG Step A successful: Saved retrieved context to {output_path}")
            return True
        except Exception as e:
            self.log(f"RAG Step A failed: Error saving context file: {e}")
            return False

    def process_saved_info(self, json_path):
        """
        Reads the saved JSON file and processes it into the required dictionaries.
        """
        self.log(f"RAG Step B: Processing saved info from {json_path}")
        context_map = {}
        id_to_symbol_map = {}
        
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                saved_data = json.load(f)
        except Exception as e:
            self.log(f"RAG Step B failed: Could not read saved file. {e}")
            return {}, {}

        for protein_id, res in saved_data.items():
            if res.get('notfound') or res.get('error'):
                id_to_symbol_map[protein_id] = protein_id
                context_map[protein_id] = "No context retrieved."
                continue

            gene_symbol = res.get('symbol', protein_id)
            id_to_symbol_map[protein_id] = gene_symbol

            summary = res.get('summary', 'No summary available.')
            go_terms_raw = res.get('go', {}).get('BP', [])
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
        """
        Orchestrates the new two-step RAG process.
        """
        if dr_df is None or diff_df is None or not overlap_ids:
            return ""
        
        # --- STEP 1: RETRIEVE AND SAVE ---
        rag_json_path = os.path.join(output_dir, "rag_retrieved_context.json")
        retrieval_success = self.retrieve_and_save_protein_info(overlap_ids, rag_json_path)
        
        if not retrieval_success:
            self.log("Could not retrieve or save RAG data. Proceeding without context.")
            context_map, id_to_symbol_map = {}, {pid: pid for pid in overlap_ids}
        else:
            # --- STEP 2: PROCESS SAVED INFO ---
            context_map, id_to_symbol_map = self.process_saved_info(rag_json_path)

        # --- STEP 3: DATA PROCESSING  ---
        self.log("Starting final data processing and prompt assembly...")
        p_col_name = 'p_value_corrected' if 'p_value_corrected' in diff_df.columns else 'p_value'
        
        # Defensive coding: ensure ID columns are strings before any operation
        dr_df['ID'] = dr_df['ID'].astype(str)
        diff_df['ID'] = diff_df['ID'].astype(str)
        
        overlap_dr = dr_df[dr_df['ID'].isin(overlap_ids)]
        overlap_diff = diff_df[diff_df['ID'].isin(overlap_ids)]
        
        if overlap_dr.empty or overlap_diff.empty:
            self.log("Error: After filtering, one of the dataframes is empty. Cannot merge.")
            return ""
            
        analysis_df = pd.merge(overlap_dr, overlap_diff, on='ID', how='inner')
        
        if analysis_df.empty:
            self.log("Error: Merged dataframe is empty. Check for ID mismatches.")
            return ""
            
        analysis_df = analysis_df.sort_values(by='ec50')
        
        analysis_df['Gene'] = analysis_df['ID'].map(id_to_symbol_map)
        analysis_df = analysis_df.rename(columns={p_col_name: 'p_value'})
        
        final_cols = ['Gene', 'ec50', 'log2FC', 'p_value', 'r_squared', 'ID']
        analysis_df = analysis_df.reindex(columns=final_cols)
        
        data_table = analysis_df[['Gene', 'ec50', 'log2FC', 'p_value', 'r_squared']].to_markdown(index=False, floatfmt=".4f")
        
        context_str = ""
        for _, row in analysis_df.iterrows():
            protein_id = str(row['ID']) # Force to string
            gene_symbol = row['Gene']
            context_str += f"\n**Gene: {gene_symbol} (ID: {protein_id})**\n{context_map.get(protein_id, 'No context retrieved.')}\n"

        prompt = (
            f"Please perform a comprehensive biochemical analysis of a proteomics study designed to identify the interactome of a specific bait molecule.\n\n"
            f"**Experiment Background (Provided by User):**\n"
            f"- **Bait Molecule:** {bait_molecule}\n"
            f"- **Experimental System:** {experimental_system} (This is a cell-free system, e.g., cell lysate. No biological processes like gene expression are occurring.)\n\n"
            "------------------------------\n"
            "**1. Experimental Data (User's Findings)**\n"
            "The user performed two types of biochemical experiments:\n"
            "  A. **Affinity-Purification Mass Spectrometry (AP-MS):** This experiment identifies proteins that physically bind to the bait molecule. The result, 'log2FC', represents the **log2 fold change in enrichment** of a protein on the bait-coated beads compared to control beads. A high positive log2FC means the protein is a strong and specific interactor.\n"
            "  B. **Competitive Binding Assay:** This experiment measures the binding affinity/specificity. A labeled bait competes with increasing amounts of unlabeled free bait. The 'EC50' value indicates the concentration of free bait needed to displace 50% of the protein binding. A low EC50 value signifies a very strong and direct interaction.\n\n"
            f"The {len(analysis_df)} proteins below are the key interactors that were significant in both experiments:\n"
            f"{data_table}\n\n"
            "------------------------------\n"
            "**2. Retrieved Biological Context (From Public Databases)**\n"
            f"{context_str}\n"
            "------------------------------\n\n"
            "**Your Task:**\n"
            f"Based on the **binding data** (log2FC and EC50) and the **retrieved biological context**, propose hypotheses about the function of the **{bait_molecule}**. Your analysis should focus on: \n"
            f"1. Why these specific proteins are binding to the bait. \n"
            f"2. What protein complexes might be forming around the bait. \n"
            f"3. How these binding events might explain the known biological effects of the **{bait_molecule}**. \n"
            f"**Crucially, do NOT interpret log2FC as a change in protein expression or upregulation.** It is a measure of binding enrichment in a cell-free system."
        )

        with open(os.path.join(output_dir, "prompt.txt"), 'w', encoding='utf-8') as file:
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
