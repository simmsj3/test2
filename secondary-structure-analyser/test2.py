import os
import sys
import json
import yaml
import logging
import pandas as pd
from collections import defaultdict

def detect_ss_events(config):
    """
    Analyzes the mesostate dynamics CSV to detect significant and
    coordinated transition events between different mesostates.

    Args:
        config (dict): The main configuration dictionary.
    """
    logging.info("--- Starting Mesostate Transition Event Detection ---")

    # --- Path and Parameter Setup ---
    run_dir = os.path.join(config['output_root_directory'], config.get('run_prefix', ''))
    data_dir = os.path.join(run_dir, config['secondary_structure_analysis_dir_name'])
    
    # +++ CHANGE: Point to the mesostate dynamics file +++
    input_csv = os.path.join(data_dir, 'mesostate_dynamics.csv')
    output_json = os.path.join(data_dir, 'mesostate_events.json')

    if not os.path.exists(input_csv):
        logging.error(f"FATAL: Input file not found at {input_csv}. Please run 'analyze_secondary_structure_dynamics' first.")
        return

    params = config.get('secondary_structure_event_detection', {})
    min_duration = params.get('min_transition_duration', 3)
    min_coordinated = params.get('min_coordinated_residues', 3)

    logging.info(f"Input data: {input_csv}")
    logging.info(f"Filtering for transitions sustained for >= {min_duration} frames.")
    logging.info(f"Reporting coordinated events involving >= {min_coordinated} residues.")

    # --- Load Data ---
    try:
        df = pd.read_csv(input_csv, index_col='residue_number')
    except Exception as e:
        logging.error(f"Failed to load or parse {input_csv}: {e}")
        return

    total_frames = len(df.columns)
    persistent_events = []

    # --- 1. Find all persistent individual residue transitions ---
    for res_idx, row in df.iterrows():
        for frame_idx in range(1, total_frames):
            state_before = row.iloc[frame_idx - 1]
            state_after = row.iloc[frame_idx]

            # Check if a change occurred
            if pd.notna(state_before) and pd.notna(state_after) and state_before != state_after:
                # Check if the new state is persistent
                if frame_idx + min_duration <= total_frames:
                    future_states = row.iloc[frame_idx : frame_idx + min_duration]
                    if all(s == state_after for s in future_states):
                        persistent_events.append({
                            "frame": int(df.columns[frame_idx]),
                            "residue_number": int(res_idx),
                            "mesostate_before": state_before,
                            "mesostate_after": state_after
                        })

    logging.info(f"Found {len(persistent_events)} total persistent individual mesostate transition events.")

    # --- 2. Group events by frame to find coordinated transitions ---
    events_by_frame = defaultdict(list)
    for event in persistent_events:
        events_by_frame[event['frame']].append(event)

    coordinated_events = []
    for frame, transitions in events_by_frame.items():
        if len(transitions) >= min_coordinated:
            coordinated_events.append({
                "frame": frame,
                "participating_residue_count": len(transitions),
                "residue_transitions": sorted(transitions, key=lambda x: x['residue_number'])
            })

    # --- 3. Generate Final Report ---
    final_report = {
        "analysis_parameters": params,
        "coordinated_mesostate_transition_events": sorted(coordinated_events, key=lambda x: x['frame'])
    }

    with open(output_json, 'w') as f:
        json.dump(final_report, f, indent=4)

    logging.info(f"Found {len(coordinated_events)} coordinated mesostate transition events.")
    logging.info(f"Event report saved to: {output_json}")
    logging.info("--- Mesostate Transition Event Detection Complete ---")


if __name__ == '__main__':
    """
    Allows for standalone execution of this script.
    Expects the path to the main config.yaml file as a command-line argument.
    """
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    config_path = sys.argv[1] if len(sys.argv) > 1 else "../config.yaml"

    if not os.path.exists(config_path):
        logging.error(f"FATAL: Config file not found at '{config_path}'")
        sys.exit(1)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    detect_ss_events(config)
