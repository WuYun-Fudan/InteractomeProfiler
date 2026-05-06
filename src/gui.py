# -*- coding: utf-8 -*-
"""
GUI module for the InteractomeProfiler application.
Handles all user interface elements and event loops.

@author: WuYun
Created on Sat Jun 28 15:06:14 2025
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import PySimpleGUI as sg
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, set_link_color_palette


# These imports work because main.py sets up the system path.
from analyzer import DoseResponseAnalyzer, DifferentialAnalyzer, AIAnalyzer

def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.abspath(".")
    
    if getattr(sys, 'frozen', False):
        return os.path.join(base_path, relative_path)
    else:
        return os.path.join(base_path, "src", relative_path)

class InteractomeProfiler:
    """Main application class for the GUI and analysis orchestration."""
    def __init__(self):
        self.analyzer = DoseResponseAnalyzer()
        self.analyzer.set_log_callback(self.log)
        self.analyzer.set_progress_callback(self.update_progress)
        
        self.diff_analyzer = DifferentialAnalyzer()
        self.diff_analyzer.set_log_callback(self.log)
        self.diff_analyzer.set_progress_callback(self.update_progress)
        
        self.ai_analyzer = AIAnalyzer()
        self.ai_analyzer.set_log_callback(self.log)

        self.output_dir = ""
        self.dr_result_path = None
        self.diff_result_path = None
        self.overlap_ids = None 
        self.window = None
        self.log_window = None
        
    def log(self, message):
        if self.log_window:
            self.log_window.print(f"[{time.strftime('%H:%M:%S')}] {message}")
        
    def update_progress(self, value, max_value=100):
        if self.window:
            self.window['-PROGRESS-'].update(current_count=value, max=max_value)
            
    def _perform_clustering_analysis(self):
        if self.analyzer.fit_results_df is None or self.overlap_ids is None:
            self.log("Error: Fit results or overlap IDs not available for clustering.")
            return

        overlap_df = self.analyzer.fit_results_df[self.analyzer.fit_results_df['ID'].isin(self.overlap_ids)].copy()
        if len(overlap_df) < 2:
            self.log("Clustering requires at least 2 proteins. Skipping dendrogram.")
            return

        self.log(f"Performing hierarchical clustering on {len(overlap_df)} overlapping proteins...")
        
        curve_series_list =[]
        for _, row in overlap_df.iterrows():
            s = pd.Series(row['y_values_norm'], index=row['x_values'])
            s.name = row['Gene']
            curve_series_list.append(s)
        cluster_df = pd.DataFrame(curve_series_list)
        imputed_df = cluster_df.apply(lambda row: row.fillna(row.mean()), axis=1)
        
        origin_dir = os.path.join(self.output_dir, "Origin_Export")
        os.makedirs(origin_dir, exist_ok=True)
        imputed_df.to_csv(os.path.join(origin_dir, "Clustering_Heatmap_Matrix.csv"))
        self.log(f"Exported Clustering matrix data for Origin to: {origin_dir}")

        data_matrix = imputed_df.values
        protein_labels = imputed_df.index.values

        try:
            linked = linkage(data_matrix, method='ward', metric='euclidean', optimal_ordering=True)
        except Exception as e:
            self.log(f"Clustering calculation failed: {e}")
            return

        fig = plt.figure(figsize=(12, 12))
        ax = fig.add_subplot(111, projection='polar')

        def plot_circular_dendrogram(linked_matrix, labels):
            ddata = dendrogram(linked_matrix, labels=labels, no_plot=True)
            max_dist = linked_matrix[:, 2].max()
            
            plt.figure() 
            dendro_with_colors = dendrogram(linked_matrix, color_threshold=0.7 * max_dist)
            plt.close()
            color_list = dendro_with_colors['color_list']

            for i, (xs, ys) in enumerate(zip(ddata['icoord'], ddata['dcoord'])):
                theta = np.array(xs) / (len(labels) * 10) * 2 * np.pi
                r = max_dist - np.array(ys)
                color = color_list[i]
                
                ax.plot([theta[0], theta[1]], [r[0], r[1]], color=color, linewidth=3)
                ax.plot([theta[3], theta[2]], [r[3], r[2]], color=color, linewidth=3)
                
                arc_theta = np.linspace(theta[1], theta[2], 100)
                arc_r = np.full_like(arc_theta, r[1])
                ax.plot(arc_theta, arc_r, color=color, linewidth=3)

            num_leaves = len(ddata['ivl'])
            for i, label in enumerate(ddata['ivl']):
                theta_label = (i + 0.5) / (num_leaves) * 2 * np.pi
                r_label = max_dist
                angle_deg = np.rad2deg(theta_label)
                if 90 < angle_deg < 270:
                    rotation = angle_deg + 180
                else:
                    rotation = angle_deg
                ax.text(theta_label, r_label * 1.13, f'{label}', rotation=rotation, ha='center', va='center', fontsize=20, fontweight='bold')
            
            return max_dist

        max_dist = plot_circular_dendrogram(linked, protein_labels)

        grid_radii = np.linspace(0, max_dist, 5)
        grid_labels =[f"{val:.1f}" for val in np.linspace(max_dist, 0, 5)]
        for r_grid, r_label in zip(grid_radii, grid_labels):
            if r_grid != max_dist :
                 ax.text(np.pi/4, r_grid, r_label, color='grey', fontsize=16, ha='center', va='center', backgroundcolor='white')

        ax.set_yticklabels([])
        ax.set_xticklabels([])
        ax.spines['polar'].set_visible(True)
        ax.set_ylim(0, max_dist)
        ax.text(0.8 * np.pi / 4, max_dist * 0.4, 'Euclidean Distance', rotation = 45, ha='center', va='center', fontsize=18, fontweight='bold', color='grey')
        
        output_path = os.path.join(self.output_dir, "overlap_dendrogram_circular.png")
        try:
            plt.savefig(output_path, dpi=600, bbox_inches='tight')
            plt.close('all')
            self.log(f"Circular dendrogram saved to: {output_path}")
        except Exception as e:
            self.log(f"Failed to save circular dendrogram: {e}")

    def create_window(self):
        sg.theme('LightGrey1')
        font = ('Arial', 10)
        title_font = ('Arial', 11, 'bold')
        
        global_settings = [[sg.Text('Ollama Model:', size=(20, 1), font=font), sg.Input('qwen3:4b', key='-AI_MODEL-', size=(15,1))],[sg.Text('Normalization Method:', size=(20, 1), font=font), sg.Combo(['None', 'TIC', 'Quantile'], default_value='TIC', key='-NORM_METHOD-', size=(10,1))],[sg.Text('Filter Immunoglobulins:', size=(20, 1), font=font), sg.Checkbox('Dose-Response', default=True, key='-FILTER_IG_DR-'), sg.Checkbox('Differential', default=True, key='-FILTER_IG_DIFF-')]
        ]
        
        dr_frame = sg.Frame('Dose-Response Analysis', [[sg.Text('Concentrations (nM, comma):', size=(22,1), font=font), sg.Input('0.01,0.1,1,10,100,1000', key='-CONC-')],[sg.Text('Number of Samples:', size=(20,1), font=font), sg.Input('6', key='-SAMPLES-', size=(5,1)), sg.Text('Replicates:', font=font), sg.Input('3', key='-REPETITION-', size=(5,1))],[sg.Text('Data File (TSV):', size=(15,1), font=font), sg.Input(key='-DR_FILE-'), sg.FileBrowse(file_types=(("TSV Files", "*.tsv"),))],[sg.Text('Output Directory:', size=(15,1), font=font), sg.Input(key='-OUTPUT-'), sg.FolderBrowse()],
            [sg.Frame('Advanced Options', [[sg.Text('Regression Method:', font=font), sg.Combo(['RGS (Recommended)', 'Standard OLS', 'L1-Norm (LAD)', 'Huber Robust', 'Least Trimmed Squares (LTS)'], default_value='RGS (Recommended)', key='-REG_METHOD-', readonly=True, size=(25, 1))],[sg.Text('Norm. Error Threshold:', font=font), sg.Slider(range=(0.1, 1.0), default_value=0.5, resolution=0.1, orientation='h', key='-ERROR_THRESHOLD-')],[sg.Text('Min Weighted R-squared:', font=font), sg.Slider(range=(0.5, 1.0), default_value=0.7, resolution=0.05, orientation='h', key='-MIN_R2-')]
            ], font=title_font)],[sg.Button('Run Dose-Response Analysis', key='-RUN_DR-', size=(30, 1), pad=(5, 10))]
        ], font=title_font)
        
        diff_frame = sg.Frame('Differential Analysis', [[sg.Text('Data File (TSV):', size=(15,1), font=font), sg.Input(key='-DIFF_FILE-'), sg.FileBrowse(file_types=(("TSV Files", "*.tsv"),))],[sg.Text('Replicates per Group:', size=(18,1), font=font), sg.Input('3', key='-DIFF_REPLICATES-', size=(5,1))],[sg.Text('Group Order:', size=(18,1), font=font), sg.Radio('Control First', "GROUP_ORDER", key='-CONTROL_FIRST-'), sg.Radio('Treatment First', "GROUP_ORDER", default=True, key='-TREATMENT_FIRST-')],[sg.Text('Fold Change Threshold:', size=(18,1), font=font), sg.Input('1.2', key='-FC_THRESHOLD-', size=(5,1))],[sg.Text('p-value Threshold:', size=(18,1), font=font), sg.Input('0.05', key='-P_THRESHOLD-', size=(5,1))],[sg.Text('Data Transformation:', size=(18,1), font=font), sg.Combo(['None', 'log2', 'log10'], default_value='None', key='-TRANSFORM-')],[sg.Text('Statistical Test:', size=(18,1), font=font), sg.Combo(['t-test', 'welch', 'mannwhitney'], default_value='t-test', key='-TEST_METHOD-')],[sg.Text('P-Value Correction:', size=(18,1), font=font), sg.Combo(['None', 'fdr_bh', 'bonferroni'], default_value='None', key='-CORRECTION-')],[sg.Checkbox('Use corrected p-values for filtering', default=True, key='-USE_CORRECTED-'), sg.Checkbox('Overlap with Up-regulated only', default=True, key='-ONLY_UP-')],[sg.Button('Run Differential Analysis', key='-RUN_DIFF-', size=(30, 1), pad=(5, 10))]
        ], font=title_font)

        overlap_frame = sg.Frame('Combined Analysis & Interpretation', [[sg.Text('Dose-Response Results:', size=(20,1), font=font, key='-DR_RESULT-')],[sg.Text('Differential Results:', size=(20,1), font=font, key='-DIFF_RESULT-')],[sg.Text('Overlap Proteins:', size=(20,1), font=font, key='-OVERLAP-')],[sg.Button('1. Plot Venn Diagram', key='-RUN_VENN-'), sg.Button('2. Plot Volcano', key='-RUN_VOLCANO-'),sg.Button('3. Plot Overlap Curves', key='-RUN_CURVES-'), sg.Button('4. Cluster Overlap Curves', key='-RUN_CLUSTER-')],
            [sg.HorizontalSeparator()],[sg.Text('AI Analysis Context:', font=title_font)],[sg.Text('Bait Molecule:', size=(28,1), font=font), sg.Input('Herceptin (Trastuzumab)', key='-BAIT_MOLECULE-', expand_x=True)],[sg.Text('Experimental System:', size=(28,1), font=font), sg.Input('HER2-positive cell lysate', key='-EXP_SYSTEM-', expand_x=True)],[sg.Button('5. Launch AI Analysis Chat', key='-RUN_AI-', size=(30, 1), button_color=('white', '#4CAF50'), pad=(5,10))]
        ], font=title_font)

        log_section = [[sg.ProgressBar(100, orientation='h', size=(60, 20), key='-PROGRESS-', bar_color=('green', 'lightgrey'))],[sg.Multiline(size=(77, 27), key='-LOG-', autoscroll=True, font=('Courier New', 9))]
        ]
        
        layout = [[sg.Text('InteractomeProfiler', font=('Arial', 16, 'bold'))],[sg.VPush()],[
                sg.Column([[sg.Frame('Global Settings', global_settings, font=title_font)],[dr_frame],
                    [diff_frame]
                ], vertical_alignment='top'),
                sg.VSeperator(),
                sg.Column([
                    [overlap_frame],[sg.Frame('Log', log_section, font=title_font)]
                ], vertical_alignment='top')
            ],
            [sg.VPush()],[sg.HorizontalSeparator()],
            [sg.Button('Exit', size=(10, 1))]
        ]
        
        icon_path = resource_path("assets/icon.ico")
        return sg.Window('InteractomeProfiler', layout, finalize=True, icon=icon_path, resizable=True)

    def run(self):
        self.window = self.create_window()
        self.log_window = self.window['-LOG-']
        self.window.set_min_size((1000, 750))
        
        while True:
            event, values = self.window.read()
            if event in (sg.WIN_CLOSED, 'Exit'): break
            
            if event == '-RUN_DR-': self.handle_dose_response(values)
            if event == '-RUN_DIFF-': self.handle_differential(values)
            if event == '-RUN_VENN-': self.handle_venn(values)
            if event == '-RUN_VOLCANO-': self.handle_volcano(values)
            if event == '-RUN_CURVES-': self.handle_curves(values)
            if event == '-RUN_CLUSTER-': self.handle_cluster(values)
            if event == '-RUN_AI-': self.handle_ai_chat(values)
        
        self.window.close()

    def handle_dose_response(self, values):
        conc, samples, repetition, file_path = values['-CONC-'], values['-SAMPLES-'], values['-REPETITION-'], values['-DR_FILE-']
        self.output_dir = values['-OUTPUT-'] or os.getcwd()
        if not all([conc, samples, repetition, file_path]):
            sg.popup_error("Please fill all required fields for Dose-Response Analysis!")
            return
        
        self.analyzer.set_parameters(conc, samples, repetition, filter_ig=values['-FILTER_IG_DR-'])
        if self.analyzer.load_data(file_path, normalization_method=values['-NORM_METHOD-']):
            os.makedirs(self.output_dir, exist_ok=True)
            self.log(f"Starting Dose-Response analysis using {values['-REG_METHOD-']}...")
            
            self.analyzer.run_analysis(self.output_dir, error_threshold=values['-ERROR_THRESHOLD-'], min_r2=values['-MIN_R2-'], reg_method=values['-REG_METHOD-'])
            
            self.dr_result_path = os.path.join(self.output_dir, "high_quality_ec50.csv")
            self.window['-DR_RESULT-'].update(f"Dose-Response Results: {os.path.basename(self.dr_result_path)}")
            sg.popup(f"Dose-Response Analysis Completed!\nResults saved to: {self.output_dir}")

    def handle_differential(self, values):
        file_path, replicates = values['-DIFF_FILE-'], values['-DIFF_REPLICATES-']
        if not (file_path and replicates):
            sg.popup_error("Please provide a data file and replicate count for Differential Analysis!")
            return
        if not self.output_dir: self.output_dir = os.getcwd()

        self.diff_analyzer.control_first = values['-CONTROL_FIRST-']
        if self.diff_analyzer.load_data(file_path, replicates, filter_ig=values['-FILTER_IG_DIFF-'], normalization_method=values['-NORM_METHOD-']):
            results_df = self.diff_analyzer.calculate_fold_change(transform=values['-TRANSFORM-'], test_method=values['-TEST_METHOD-'], correction_method=values['-CORRECTION-'])
            self.diff_analyzer.filter_significant_proteins(results_df, float(values['-FC_THRESHOLD-']), float(values['-P_THRESHOLD-']), use_corrected=values['-USE_CORRECTED-'])
            
            self.diff_result_path = os.path.join(self.output_dir, "differential_analysis_results.csv")
            results_df.to_csv(self.diff_result_path, index=False)
            self.log(f"Differential analysis results saved to: {self.diff_result_path}")
            self.window['-DIFF_RESULT-'].update(f"Differential Results: {os.path.basename(self.diff_result_path)}")
            sg.popup(f"Differential Analysis Completed!\nResults saved to: {self.output_dir}")

    def handle_venn(self, values):
        if not self.dr_result_path or self.diff_analyzer.significant_df is None:
            sg.popup_error("Please complete both analyses and ensure significant proteins were found first!")
            return
        
        dr_df = pd.read_csv(self.dr_result_path)
        diff_sig_df = self.diff_analyzer.significant_df
        
        diff_proteins = set(diff_sig_df[diff_sig_df['Direction'] == 'Up']['ID']) if values['-ONLY_UP-'] else set(diff_sig_df['ID'])
        dr_proteins = set(dr_df['ID'])
        
        self.overlap_ids = list(dr_proteins & diff_proteins)
        
        DifferentialAnalyzer.plot_venn(dr_proteins, diff_proteins, output_dir=self.output_dir, overlap_ids=self.overlap_ids)
        
        overlap_df = diff_sig_df[diff_sig_df['ID'].isin(self.overlap_ids)][['ID', 'Gene']]
        overlap_df.to_csv(os.path.join(self.output_dir, "overlap_proteins.csv"), index=False)
        
        self.window['-OVERLAP-'].update(f"Overlap Proteins: {len(self.overlap_ids)}")
        self.log(f"Found {len(self.overlap_ids)} overlapping proteins. Venn diagram and list saved.")
        sg.popup("Venn Diagram Generated!")
        
    def handle_volcano(self, values):
        if self.diff_analyzer.results_df is None or self.overlap_ids is None:
            sg.popup_error("Please run the differential and Venn analyses first!")
            return
        
        self.diff_analyzer.plot_volcano(
            self.diff_analyzer.results_df,
            overlap_ids=self.overlap_ids,
            fc_threshold=float(values['-FC_THRESHOLD-']),
            p_threshold=float(values['-P_THRESHOLD-']),
            output_dir=self.output_dir,
            use_corrected=values['-USE_CORRECTED-']
        )
        sg.popup("Volcano Plot Generated!")

    def handle_curves(self, values):
        if self.overlap_ids is None:
            sg.popup_error("Please run Venn analysis to identify overlap proteins first!")
            return
        
        curve_dir = os.path.join(self.output_dir, "overlap_dose_response_curves")
        self.analyzer.plot_curves_for_overlap(self.overlap_ids, curve_dir, min_r2=values['-MIN_R2-'])
        self.log(f"Dose-response curves for overlap proteins saved to: {curve_dir}")
        sg.popup(f"Curves for overlap proteins saved to:\n{curve_dir}")

    def handle_cluster(self, values):
        if self.overlap_ids is None:
            sg.popup_error("Please run Venn analysis to identify overlap proteins first!")
            return
        
        self._perform_clustering_analysis()
        self.log("Hierarchical clustering analysis completed.")
        sg.popup(f"Dendrogram for overlap proteins saved to:\n{self.output_dir}")

    def handle_ai_chat(self, values):
        if not all([self.dr_result_path, self.diff_result_path, self.overlap_ids is not None]):
            sg.popup_error("Please complete the full analysis workflow (Dose-Response, Differential, and Venn) to generate overlap data before launching the AI chat.")
            return

        bait_molecule = values['-BAIT_MOLECULE-']
        exp_system = values['-EXP_SYSTEM-']

        if not bait_molecule or not exp_system:
            sg.popup_error("Please provide the Bait Molecule and Experimental System for the AI analysis context.")
            return            
        
        if not self.ai_analyzer.initialize_chatbot(model=values['-AI_MODEL-']):
            sg.popup_error("Failed to initialize AI. Is Ollama running?")
            return

        ai_layout = [[sg.Multiline(size=(90, 25), key='-AI_OUTPUT-', autoscroll=True, font=('Arial', 10), background_color='#FFFFE0', disabled=True, text_color='black')],[sg.ProgressBar(100, orientation='h', size=(80, 20), key='-AI_PROGRESS-', bar_color=('#4CAF50', '#C0C0C0'), visible=False)],[sg.Input(key='-AI_INPUT-', expand_x=True, do_not_clear=False), sg.Button('Send', key='-SEND_AI-'), sg.Button('Stop', key='-STOP_AI-', disabled=True)],[sg.Button('Save Chat', key='-SAVE_CHAT-'), sg.Button('Close')]
        ]
        ai_window = sg.Window('AI Analysis Chat', ai_layout, finalize=True, modal=True, resizable=True)
        ai_window.set_min_size((600, 400))

        try:
            dr_df = pd.read_csv(self.dr_result_path)
            diff_df = pd.read_csv(self.diff_result_path)
            self.log(f"Generating AI prompt for bait '{bait_molecule}' in system '{exp_system}'. ")
            initial_prompt = self.ai_analyzer.generate_initial_analysis_prompt(
                dr_df, diff_df, self.overlap_ids, bait_molecule, exp_system, output_dir=self.output_dir
            )
            
            if not initial_prompt:
                ai_window['-AI_OUTPUT-'].update(disabled=False)
                ai_window['-AI_OUTPUT-'].print("Could not generate initial prompt. Data might be missing.", text_color='red')
                ai_window['-AI_OUTPUT-'].update(disabled=True)
            else:
                ai_window['-AI_OUTPUT-'].update(disabled=False)
                ai_window['-AI_OUTPUT-'].print(f"Sending initial analysis request for {len(self.overlap_ids)} proteins...", text_color='blue')
                ai_window['-AI_OUTPUT-'].update(disabled=True)
                ai_window['-AI_PROGRESS-'].update(visible=True, current_count=0)
                ai_window['-SEND_AI-'].update(disabled=True)
                ai_window['-STOP_AI-'].update(disabled=False)
                
                def stream_callback(token):
                    if ai_window: ai_window.write_event_value('-STREAM_TOKEN-', token)
                
                def done_callback():
                    if ai_window: ai_window.write_event_value('-STREAM_DONE-', None)

                self.ai_analyzer.start_analysis_thread(initial_prompt, stream_callback, done_callback)
        except Exception as e:
            ai_window['-AI_OUTPUT-'].update(disabled=False)
            ai_window['-AI_OUTPUT-'].print(f"Error loading data for AI analysis: {e}", text_color='red')
            ai_window['-AI_OUTPUT-'].update(disabled=True)

        first_token_received = False
        while True:
            event, values = ai_window.read()
            if event in (sg.WIN_CLOSED, 'Close'):
                self.ai_analyzer.stop_ai()
                break

            if event == '-SEND_AI-':
                user_input = values['-AI_INPUT-']
                if user_input.strip():
                    ai_window['-AI_OUTPUT-'].update(disabled=False)
                    ai_window['-AI_OUTPUT-'].print(f"\n\n> You: {user_input}\n", text_color='darkblue')
                    ai_window['-AI_OUTPUT-'].update(disabled=True)
                    ai_window['-AI_PROGRESS-'].update(visible=True, current_count=0)
                    ai_window['-SEND_AI-'].update(disabled=True)
                    ai_window['-STOP_AI-'].update(disabled=False)
                    first_token_received = False
                    self.ai_analyzer.send_message_thread(user_input, stream_callback, done_callback)

            elif event == '-STREAM_TOKEN-':
                if not first_token_received:
                    ai_window['-AI_PROGRESS-'].update(visible=False)
                    ai_window['-AI_OUTPUT-'].update(disabled=False)
                    ai_window['-AI_OUTPUT-'].print("\n> Assistant:", text_color='darkgreen', end='')
                    first_token_received = True
                
                token = values[event]
                ai_window['-AI_OUTPUT-'].print(token, text_color='black', end='')
                ai_window['-AI_OUTPUT-'].update(disabled=True)

            elif event == '-STREAM_DONE-':
                ai_window['-AI_PROGRESS-'].update(visible=False)
                ai_window['-SEND_AI-'].update(disabled=False)
                ai_window['-STOP_AI-'].update(disabled=True)
                first_token_received = False

            elif event == '-STOP_AI-':
                self.ai_analyzer.stop_ai()
                ai_window['-AI_OUTPUT-'].update(disabled=False)
                ai_window['-AI_OUTPUT-'].print("\n\n--- Generation stopped by user ---\n", text_color='red')
                ai_window['-AI_OUTPUT-'].update(disabled=True)
                ai_window['-AI_PROGRESS-'].update(visible=False)
                ai_window['-SEND_AI-'].update(disabled=False)
                ai_window['-STOP_AI-'].update(disabled=True)

            elif event == '-SAVE_CHAT-':
                chat_content = ai_window['-AI_OUTPUT-'].get()
                save_path = sg.popup_get_file('Save Chat As', save_as=True, default_extension=".txt", file_types=(("Text Files", "*.txt"),))
                if save_path:
                    with open(save_path, 'w', encoding='utf-8') as f:
                        f.write(chat_content)
                    sg.popup(f"Chat saved to:\n{save_path}")
        
        ai_window.close()
