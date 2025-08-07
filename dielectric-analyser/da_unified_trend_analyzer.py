import os
import sys
import json
import yaml
import numpy as np
import logging
from scipy import stats
from collections import defaultdict

def calculate_adjusted_r_squared(r_squared, n_samples, k_params):
    """Calculates Adjusted R-squared, a metric that penalizes model complexity."""
    if n_samples <= k_params + 1:
        return 0.0
    return 1 - (1 - r_squared) * (n_samples - 1) / (n_samples - k_params - 1)

def analyze_unified_trends(config):
    """
    Performs a unified trend analysis, fitting both a global linear and a 
    segmented linear model to each residue's time-series, then selecting the
    best model based on the Adjusted R-squared value.
    """
    # --- Path construction and config loading ---
    if 'dielectric_analysis_dir_name' in config and 'output_root_directory' in config:
        run_dir = os.path.join(config['output_root_directory'], config.get('run_prefix', ''))
        input_dir = os.path.join(run_dir, config['dielectric_analysis_dir_name'])
    else:
        input_dir = config.get('dielectric_analysis_output_dir', '.')

    summary_filepath = os.path.join(input_dir, 'dielectric_summary.json')
    output_filepath = os.path.join(input_dir, 'dielectric_trends_report.json')

    if not os.path.exists(summary_filepath):
        logging.error(f"Dielectric summary file not found at {summary_filepath}. Cannot run unified trend analysis.")
        return

    linear_params = config.get('dielectric_trend_analysis', {})
    segmented_params = config.get('dielectric_segmented_analysis', {})
    r_squared_threshold = linear_params.get('r_squared_threshold', 0.5)
    window_size = segmented_params.get('segmented_window_size', 8)
    slope_change_threshold = segmented_params.get('slope_change_threshold', 0.05)
    min_segment_length = segmented_params.get('min_segment_length', 5)

    logging.info("--- Starting Unified Dielectric Trend Analysis (with Model Selection) ---")
    
    with open(summary_filepath, 'r') as f: data = json.load(f)
    residue_data = data.get('full_residue_dielectric_data', {})
    if not residue_data: logging.warning("No data found. Aborting."); return

    unified_trends = []

    for res_id, res_info in residue_data.items():
        timeseries = res_info.get('full_time_series')
        if not timeseries or len(timeseries) < 2 * window_size: continue
        
        y_values = np.array(timeseries); x_frames = np.arange(len(y_values)); n_samples = len(y_values)

        # 1. Fit Global Linear Model
        slope_lin, _, r_val_lin, _, _ = stats.linregress(x_frames, y_values)
        r2_lin = r_val_lin**2
        adj_r2_lin = calculate_adjusted_r_squared(r2_lin, n_samples, 2)
        
        best_model = {
            "type": "Global Linear", "adjusted_r_squared": adj_r2_lin,
            "segments": [{"start_frame": 0, "end_frame": n_samples, "slope": round(slope_lin, 4), "r_squared": round(r2_lin, 3)}]
        }

        # 2. Attempt to Fit Segmented Model
        slopes = [stats.linregress(np.arange(window_size), y_values[i:i+window_size]).slope for i in range(n_samples - window_size + 1)]
        breakpoints = {0}
        for i in range(1, len(slopes)):
            if abs(slopes[i] - slopes[i-1]) > slope_change_threshold:
                breakpoints.add(i)
        
        segments_info = []
        unique_breakpoints = sorted(list(breakpoints))
        for i in range(len(unique_breakpoints)):
            start = unique_breakpoints[i]
            end = unique_breakpoints[i+1] if i + 1 < len(unique_breakpoints) else n_samples
            if (end - start) >= min_segment_length:
                segments_info.append({"start": start, "end": end})

        if len(segments_info) > 1:
            total_ss = np.sum((y_values - np.mean(y_values))**2)
            residual_ss = 0
            segmented_details = []
            
            for seg in segments_info:
                start, end = seg['start'], seg['end']
                seg_x, seg_y = x_frames[start:end], y_values[start:end]
                slope, intercept, r_val, _, _ = stats.linregress(seg_x, seg_y)
                
                # *** FIX: RESTORED NARRATIVE DESCRIPTION LOGIC ***
                if abs(slope) < 0.05: desc = "Largely stable."
                elif abs(slope) < 0.2: desc = "Slight burial trend." if slope < 0 else "Slight exposure trend."
                else: desc = "Strong burial trend." if slope < 0 else "Strong exposure trend."
                
                segmented_details.append({
                    "start_frame": start, "end_frame": end, "slope": round(slope, 4),
                    "r_squared": round(r_val**2, 3), "description": desc
                })
                
                predicted_y = slope * seg_x + intercept
                residual_ss += np.sum((seg_y - predicted_y)**2)
                
            r2_seg = 1 - (residual_ss / total_ss) if total_ss > 1e-6 else 0
            k_params = len(segments_info) * 2 - (len(segments_info) - 1)
            adj_r2_seg = calculate_adjusted_r_squared(r2_seg, n_samples, k_params)

            # 3. Model Selection
            if adj_r2_seg > adj_r2_lin:
                 best_model = {"type": "Segmented Linear", "adjusted_r_squared": adj_r2_seg, "segments": segmented_details}

        # 4. Final Report Generation for this Residue
        if best_model['adjusted_r_squared'] >= r_squared_threshold:
            unified_trends.append({"residue_id": res_id, "amino_acid": res_info['amino_acid'], "best_fit_model": best_model})

    unified_trends.sort(key=lambda x: x['best_fit_model']['adjusted_r_squared'], reverse=True)

    final_report = {"analysis_parameters": {**linear_params, **segmented_params}, "unified_dielectric_trends": unified_trends}
    with open(output_filepath, 'w') as f: json.dump(final_report, f, indent=4)
        
    logging.info(f"--- Unified Dielectric Trend Analysis Complete ---")
    logging.info(f"Found {len(unified_trends)} residues with significant trends and selected the best model for each.")
    logging.info(f"Report saved to: {output_filepath}")

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    config_path = sys.argv[1] if len(sys.argv) > 1 else "../config.yaml"
    if not os.path.exists(config_path): logging.error(f"FATAL: Config not found at '{config_path}'"); sys.exit(1)
    with open(config_path, 'r') as f: config = yaml.safe_load(f)
    analyze_unified_trends(config)
