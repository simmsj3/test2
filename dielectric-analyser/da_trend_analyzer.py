import os
import sys
import json
import yaml
import numpy as np
import logging
from scipy import stats  # We will use this for the linear regression

def analyze_dielectric_trends(config):
    """
    Analyzes the dielectric summary file to detect residues with significant,
    long-term linear trends in their dielectric environment using linear regression.

    Args:
        config (dict): A configuration dictionary passed from main.py or loaded from YAML.
    """
    # --- Robust Path Construction ---
    if 'dielectric_analysis_dir_name' in config and 'output_root_directory' in config:
        run_dir = os.path.join(config['output_root_directory'], config.get('run_prefix', ''))
        input_dir = os.path.join(run_dir, config['dielectric_analysis_dir_name'])
    else:
        # Fallback for simpler testing if only the direct path is provided in a test config
        input_dir = config.get('dielectric_analysis_output_dir', '.')

    summary_filepath = os.path.join(input_dir, 'dielectric_summary.json')
    output_filepath = os.path.join(input_dir, 'dielectric_trends_report.json')

    if not os.path.exists(summary_filepath):
        logging.error(f"Dielectric summary file not found at {summary_filepath}. Cannot run trend analysis.")
        return

    # --- Load Trend Analysis Parameters ---
    trend_params = config.get('dielectric_trend_analysis', {})
    r_squared_threshold = trend_params.get('r_squared_threshold', 0.5)
    
    logging.info("--- Starting Dielectric Trend Analysis ---")
    logging.info(f"Using R-squared threshold for significance: {r_squared_threshold}")
    logging.info(f"Loading data from: {summary_filepath}")

    with open(summary_filepath, 'r') as f:
        data = json.load(f)

    residue_data = data.get('full_residue_dielectric_data', {})
    if not residue_data:
        logging.warning("No 'full_residue_dielectric_data' found in summary. Aborting trend analysis.")
        return

    progressive_exposure_trends = []
    progressive_burial_trends = []

    # Iterate through each residue to perform linear regression
    for res_id, res_info in residue_data.items():
        timeseries = res_info.get('full_time_series')
        if not timeseries or len(timeseries) < 10:  # Need a minimum number of points for a meaningful trend
            continue
        
        # Create an array representing the frame numbers (x-axis)
        x_frames = np.arange(len(timeseries))
        y_values = np.array(timeseries)

        # Perform the linear regression using scipy.stats
        # This function returns slope, intercept, r_value, p_value, and std_err
        slope, intercept, r_value, p_value, std_err = stats.linregress(x_frames, y_values)
        
        # The R-squared value is the square of the r_value
        r_squared = r_value**2

        # Check if the trend is strong enough to be considered significant
        if r_squared >= r_squared_threshold:
            trend_details = {
                "residue_id": res_id,
                "amino_acid": res_info['amino_acid'],
                "trend_slope_per_frame": round(slope, 4),
                "r_squared": round(r_squared, 3),
                "p_value": round(p_value, 5)
            }

            # Classify the trend based on the slope
            if slope > 0:
                trend_details["details"] = "This residue shows a significant, sustained trend of becoming more exposed to solvent over the trajectory."
                progressive_exposure_trends.append(trend_details)
            else:
                trend_details["details"] = "This residue shows a significant, sustained trend of becoming more buried and less solvent-accessible over the trajectory."
                progressive_burial_trends.append(trend_details)

    # --- Generate the Final Report ---
    # Sort the results by the strength of the trend (R-squared)
    progressive_exposure_trends.sort(key=lambda x: x['r_squared'], reverse=True)
    progressive_burial_trends.sort(key=lambda x: x['r_squared'], reverse=True)
    
    final_report = {
        "analysis_parameters": {
            "r_squared_threshold": r_squared_threshold
        },
        "progressive_exposure_trends": progressive_exposure_trends,
        "progressive_burial_trends": progressive_burial_trends
    }
    
    with open(output_filepath, 'w') as f:
        json.dump(final_report, f, indent=4)
        
    logging.info("--- Dielectric Trend Analysis Complete ---")
    logging.info(f"Found {len(progressive_exposure_trends)} residues with a significant 'Progressive Exposure' trend.")
    logging.info(f"Found {len(progressive_burial_trends)} residues with a significant 'Progressive Burial' trend.")
    logging.info(f"Trend analysis report saved to: {output_filepath}")


if __name__ == '__main__':
    # This block enables robust standalone execution
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # Use the robust config loading pattern
    config_path = sys.argv[1] if len(sys.argv) > 1 else "../config.yaml"

    if not os.path.exists(config_path):
        logging.error(f"FATAL: Configuration file not found at '{config_path}'")
        logging.error("Usage: python3 da_trend_analyzer.py [path/to/your/config.yaml]")
        sys.exit(1)

    logging.info(f"Loading configuration from: {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Call the main analysis function with the loaded configuration
    analyze_dielectric_trends(config)
