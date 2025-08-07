import os
import sys
import json
import yaml
import numpy as np
import logging
from collections import defaultdict
from scipy import stats

def analyze_segmented_trends(config):
    """
    Analyzes dielectric time-series to find residues with distinct linear segments,
    indicating multi-phase changes in their environment.

    Args:
        config (dict): A configuration dictionary passed from main.py or loaded from YAML.
    """
    # --- Robust Path Construction ---
    if 'dielectric_analysis_dir_name' in config and 'output_root_directory' in config:
        run_dir = os.path.join(config['output_root_directory'], config.get('run_prefix', ''))
        input_dir = os.path.join(run_dir, config['dielectric_analysis_dir_name'])
    else:
        input_dir = config.get('dielectric_analysis_output_dir', '.')

    summary_filepath = os.path.join(input_dir, 'dielectric_summary.json')
    output_filepath = os.path.join(input_dir, 'dielectric_segmented_report.json')

    if not os.path.exists(summary_filepath):
        logging.error(f"Dielectric summary file not found at {summary_filepath}. Cannot run segmented trend analysis.")
        return

    # --- Load Analysis Parameters ---
    params = config.get('dielectric_segmented_analysis', {})
    window_size = params.get('segmented_window_size', 10)
    slope_change_threshold = params.get('slope_change_threshold', 0.2)
    min_segment_length = params.get('min_segment_length', 5)
    
    logging.info("--- Starting Dielectric Segmented Trend Analysis ---")
    logging.info(f"Using window size: {window_size}, slope change threshold: {slope_change_threshold}")
    logging.info(f"Loading data from: {summary_filepath}")

    with open(summary_filepath, 'r') as f:
        data = json.load(f)

    residue_data = data.get('full_residue_dielectric_data', {})
    if not residue_data:
        logging.warning("No 'full_residue_dielectric_data' found. Aborting analysis.")
        return

    segmented_trends = []

    for res_id, res_info in residue_data.items():
        timeseries = res_info.get('full_time_series')
        if not timeseries or len(timeseries) < 2 * window_size:
            continue
        
        y_values = np.array(timeseries)
        
        # 1. Calculate slopes for all sliding windows
        slopes = []
        for i in range(len(y_values) - window_size + 1):
            x_win = np.arange(window_size)
            y_win = y_values[i:i+window_size]
            slope, _, _, _, _ = stats.linregress(x_win, y_win)
            slopes.append(slope)
        
        # 2. Identify breakpoints where the slope changes dramatically
        breakpoints = [0] # The first segment always starts at frame 0
        for i in range(1, len(slopes)):
            if abs(slopes[i] - slopes[i-1]) > slope_change_threshold:
                # The breakpoint is the start of the window where the change was detected
                breakpoints.append(i) 
        
        # 3. Create segments from breakpoints and filter out short ones
        segments_info = []
        # Ensure breakpoints are unique and sorted
        unique_breakpoints = sorted(list(set(breakpoints)))
        
        for i in range(len(unique_breakpoints)):
            start_frame = unique_breakpoints[i]
            end_frame = unique_breakpoints[i+1] if i + 1 < len(unique_breakpoints) else len(y_values)
            
            if (end_frame - start_frame) >= min_segment_length:
                segments_info.append({"start": start_frame, "end": end_frame})

        # 4. If more than one valid segment exists, analyze and report
        if len(segments_info) > 1:
            final_segments_data = []
            for i, seg in enumerate(segments_info):
                start, end = seg['start'], seg['end']
                seg_y = y_values[start:end]
                seg_x = np.arange(len(seg_y))
                
                slope, _, r_val, _, _ = stats.linregress(seg_x, seg_y)
                
                # Describe the trend
                if abs(slope) < 0.05: desc = "Largely stable."
                elif slope > 0: desc = "Moderate exposure trend."
                else: desc = "Moderate burial trend."

                final_segments_data.append({
                    "segment": i + 1,
                    "start_frame": start,
                    "end_frame": end,
                    "slope": round(slope, 4),
                    "r_squared": round(r_val**2, 3),
                    "description": desc
                })
            
            segmented_trends.append({
                "residue_id": res_id,
                "amino_acid": res_info['amino_acid'],
                "number_of_segments": len(final_segments_data),
                "segments": final_segments_data
            })

    # Sort final results by the number of segments (most complex first)
    segmented_trends.sort(key=lambda x: x['number_of_segments'], reverse=True)

    final_report = {
        "analysis_parameters": params,
        "segmented_trends": segmented_trends
    }

    with open(output_filepath, 'w') as f:
        json.dump(final_report, f, indent=4)
        
    logging.info("--- Segmented Trend Analysis Complete ---")
    logging.info(f"Found {len(segmented_trends)} residues with significant multi-phase trends.")
    logging.info(f"Segmented trend report saved to: {output_filepath}")

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    config_path = sys.argv[1] if len(sys.argv) > 1 else "../config.yaml"
    if not os.path.exists(config_path):
        logging.error(f"FATAL: Config not found at '{config_path}'"); sys.exit(1)
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    analyze_segmented_trends(config)
