import os
import sys
import json
import yaml
import logging
import numpy as np
from collections import defaultdict

def summarize_dielectrics(config):
    """
    Analyzes a directory of per-frame dielectric JSON files to create a 
    single trajectory-level summary. It identifies residues with dynamic 
    dielectric environments.

    Args:
        config (dict): A configuration dictionary passed from main.py or loaded from YAML.
    """
    # --- Robust Path Construction ---
    # This logic correctly builds the full path from the config dictionary,
    # making the script functional for both workflow and standalone execution.
    if 'dielectric_analysis_dir_name' in config and 'output_root_directory' in config:
        run_dir = os.path.join(config['output_root_directory'], config.get('run_prefix', ''))
        input_dir = os.path.join(run_dir, config['dielectric_analysis_dir_name'])
    else:
        # Fallback for simpler testing if only the direct path is provided in a test config
        input_dir = config.get('dielectric_analysis_output_dir', '.')

    params = config.get('dielectric_analysis', {})
    sd_threshold = params.get('dielectric_sd_threshold', 0.5)
    output_filename = os.path.join(input_dir, 'dielectric_summary.json')

    logging.info("--- Starting Dielectric Summarization ---")
    logging.info(f"Input directory: {input_dir}")
    logging.info(f"Standard deviation threshold for dynamic residues: {sd_threshold}")

    # Discover and sort per-frame JSON files
    try:
        # Assumes a naming convention like "file00000_..." for chronological sorting
        json_files = sorted(
            [f for f in os.listdir(input_dir) if f.endswith('_dielectric.json')],
            key=lambda x: int(''.join(filter(str.isdigit, x.split('_')[0])))
        )
    except (IndexError, ValueError) as e:
        logging.warning(f"Could not sort files based on standard numeric prefix. Falling back to alphabetical sort. Error: {e}")
        json_files = sorted([f for f in os.listdir(input_dir) if f.endswith('_dielectric.json')])

    if not json_files:
        logging.warning(f"No '_dielectric.json' files found in {input_dir}. Cannot generate summary.")
        return

    logging.info(f"Found {len(json_files)} per-frame dielectric files to process.")

    # Aggregate data across all frames
    residue_time_series = defaultdict(lambda: {'amino_acid': None, 'values': []})

    for json_file in json_files:
        file_path = os.path.join(input_dir, json_file)
        with open(file_path, 'r') as f:
            try:
                data = json.load(f)
                for res_id, values in data.items():
                    # Store amino acid info from the first frame encountered
                    if residue_time_series[res_id]['amino_acid'] is None:
                        residue_time_series[res_id]['amino_acid'] = values.get('amino_acid', 'UNK')
                    
                    residue_time_series[res_id]['values'].append(values.get('dielectric_value'))
            except json.JSONDecodeError:
                logging.warning(f"Could not parse JSON from {json_file}. Skipping.")
                continue

    # Perform statistical analysis
    residue_stats = {}
    for res_id, data in residue_time_series.items():
        if not data['values'] or all(v is None for v in data['values']):
            continue # Skip residues with no data
        
        valid_values = [v for v in data['values'] if v is not None]
        if not valid_values:
            continue

        mean_val = np.mean(valid_values)
        std_dev = np.std(valid_values)
        
        residue_stats[res_id] = {
            'amino_acid': data['amino_acid'],
            'mean_dielectric': round(mean_val, 4),
            'std_dev_dielectric': round(std_dev, 4),
            'full_time_series': data['values']
        }

    # Identify environmentally dynamic residues
    dynamic_residues = []
    # Sort by res_id as integer for logical ordering in the report
    sorted_res_ids = sorted(residue_stats.keys(), key=int) 
    
    for res_id in sorted_res_ids:
        stats = residue_stats[res_id]
        if stats['std_dev_dielectric'] >= sd_threshold:
            dynamic_residues.append({
                'residue_id': res_id,
                'amino_acid': stats['amino_acid'],
                'mean_dielectric': stats['mean_dielectric'],
                'std_dev_dielectric': stats['std_dev_dielectric']
            })
            
    # Sort dynamic residues by standard deviation (highest first) for prominence
    dynamic_residues_sorted = sorted(dynamic_residues, key=lambda x: x['std_dev_dielectric'], reverse=True)

    # Generate final LLM-ready summary
    final_summary = {
        'analysis_parameters': {
            'dielectric_sd_threshold': sd_threshold,
            'total_frames_processed': len(json_files),
        },
        'environmentally_dynamic_residues_summary': {
            'count': len(dynamic_residues_sorted),
            'residues': dynamic_residues_sorted
        },
        'full_residue_dielectric_data': residue_stats
    }
    
    # Save the summary file
    with open(output_filename, 'w') as f:
        json.dump(final_summary, f, indent=4)

    logging.info(f"Successfully generated dielectric summary: {output_filename}")
    logging.info(f"Identified {len(dynamic_residues_sorted)} environmentally dynamic residues.")
    logging.info("--- Dielectric Summarization Complete ---")


if __name__ == '__main__':
    # This block enables robust standalone execution
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # Use the robust config loading pattern
    config_path = sys.argv[1] if len(sys.argv) > 1 else "../config.yaml"

    if not os.path.exists(config_path):
        logging.error(f"FATAL: Configuration file not found at '{config_path}'")
        logging.error("Usage: python3 da_summarize_dielectrics.py [path/to/your/config.yaml]")
        sys.exit(1)

    logging.info(f"Loading configuration from: {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Call the main analysis function with the loaded configuration
    summarize_dielectrics(config)
