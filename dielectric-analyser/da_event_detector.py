import os
import sys
import json
import yaml
import numpy as np
import logging
from collections import defaultdict

def detect_dielectric_events(config):
    """
    Analyzes the dielectric summary file to find an optimal Z-score threshold
    and then detects and characterizes sustained events.

    Args:
        config (dict): A configuration dictionary passed from main.py or loaded from a YAML file.
    """
    # --- Robust Path Construction ---
    if 'dielectric_analysis_dir_name' in config and 'output_root_directory' in config:
        run_dir = os.path.join(config['output_root_directory'], config.get('run_prefix', ''))
        input_dir = os.path.join(run_dir, config['dielectric_analysis_dir_name'])
    else:
        input_dir = config.get('dielectric_analysis_output_dir', '.')

    summary_filepath = os.path.join(input_dir, 'dielectric_summary.json')
    output_filepath = os.path.join(input_dir, 'dielectric_events_report.json')

    if not os.path.exists(summary_filepath):
        logging.error(f"Dielectric summary file not found at {summary_filepath}. Cannot run event detection.")
        return

    # --- Load All Parameters ---
    event_params = config.get('dielectric_event_detection', {})
    trans_window_size = event_params.get('transition_window_size', 15)
    trans_abs_threshold = event_params.get('transition_absolute_threshold', 5.0)
    trans_fold_change_threshold = event_params.get('transition_fold_change_threshold', 1.5)
    search_start_z = event_params.get('search_start_zscore', 3.5)
    search_min_z = event_params.get('search_min_zscore', 1.5)
    search_step_z = event_params.get('search_step_zscore', 0.1)
    spike_window_size = event_params.get('spike_rolling_window', 5)
    spike_min_duration = event_params.get('spike_min_duration', 3)
    
    logging.info("--- Starting Dielectric Event Detection with Auto-Tuning for Sustained Spikes ---")
    logging.info(f"Requiring spike events to be sustained for at least {spike_min_duration} frames.")
    
    with open(summary_filepath, 'r') as f:
        data = json.load(f)
    residue_data = data.get('full_residue_dielectric_data', {})
    if not residue_data: logging.warning("No 'full_residue_dielectric_data' found. Aborting."); return

    # --- Auto-Tuning Search Loop ---
    current_z_score = search_start_z
    final_report = {}
    
    while current_z_score >= search_min_z:
        logging.info(f"--- Testing Z-score threshold: {current_z_score:.2f} ---")
        
        all_raw_spikes = []
        all_transitions = []
        for res_id, res_info in residue_data.items():
            timeseries = np.array(res_info['full_time_series'])
            if len(timeseries) < 2 * trans_window_size: continue
            
            # Detect Transitions
            for i in range(len(timeseries) - (2 * trans_window_size) + 1):
                win1 = timeseries[i:i+trans_window_size]; win2 = timeseries[i+trans_window_size:i+(2*trans_window_size)]
                m1=np.mean(win1); m2=np.mean(win2)
                if abs(m2-m1) >= trans_abs_threshold and (max(m2/m1, m1/m2) if m1>1e-6 and m2>1e-6 else float('inf')) >= trans_fold_change_threshold:
                    all_transitions.append({"residue_id": res_id, "amino_acid": res_info['amino_acid'], "start_frame": i, "end_frame": i+(2*trans_window_size), "transition_midpoint_frame": i+trans_window_size, "event_type": "Exposure" if m2>m1 else "Burial", "mean_before": round(m1,2), "mean_after": round(m2,2)})

            # Detect all individual raw spikes at the current Z-score
            for i in range(len(timeseries) - spike_window_size):
                window = timeseries[i:i+spike_window_size]
                mean=np.mean(window); std=np.std(window)
                if std > 1e-6 and abs((timeseries[i]-mean)/std) >= current_z_score:
                    all_raw_spikes.append({"residue_id": res_id, "frame": i, "z_score": round((timeseries[i]-mean)/std, 2)})

        # Filter for SUSTAINED Spikes
        sustained_spikes = []
        spikes_by_res = defaultdict(list)
        for s in all_raw_spikes: spikes_by_res[s['residue_id']].append(s)

        for res_id, events in spikes_by_res.items():
            if len(events) < spike_min_duration: continue
            events.sort(key=lambda x: x['frame'])
            for i in range(len(events) - spike_min_duration + 1):
                # Check if the next 'spike_min_duration' events are consecutive
                is_consecutive = all(events[i+j]['frame'] == events[i]['frame'] + j for j in range(spike_min_duration))
                if is_consecutive:
                    # To avoid adding sub-events, check if this is the start of a new sequence
                    if i > 0 and events[i-1]['frame'] == events[i]['frame'] - 1:
                        continue
                    sustained_spikes.append({"residue_id": res_id, "amino_acid": residue_data[res_id]['amino_acid'], "start_frame": events[i]['frame'], "duration": spike_min_duration, "avg_z_score": round(np.mean([e['z_score'] for e in events[i:i+spike_min_duration]]), 2)})
        
        # --- *** FIX STARTS HERE *** ---
        # --- Replace buggy list comprehensions with clear, correct for-loops ---
        
        # 1. Group Transitions by frame and type
        coord_trans_grouped = defaultdict(lambda: defaultdict(list))
        for t in all_transitions:
            coord_trans_grouped[t["transition_midpoint_frame"]][t["event_type"]].append(t)
        
        # 2. Extract lists of transitions only where coordination > 1
        found_transitions = []
        for frame, events_by_type in coord_trans_grouped.items():
            for event_type, details_list in events_by_type.items():
                if len(details_list) > 1:
                    found_transitions.append(details_list)
        
        # 3. Group Sustained Spikes by start frame
        coord_spikes_grouped = defaultdict(list)
        for s in sustained_spikes:
            coord_spikes_grouped[s["start_frame"]].append(s)

        # 4. Extract lists of sustained spikes only where coordination > 1
        found_spikes = []
        for frame, details_list in coord_spikes_grouped.items():
            if len(details_list) > 1:
                found_spikes.append(details_list)
        # --- *** FIX ENDS HERE *** ---
        
        if len(found_transitions) > 0 and len(found_spikes) > 0:
            logging.info(f"SUCCESS: Found {len(found_transitions)} transition event(s) and {len(found_spikes)} sustained spike event(s) at Z-score {current_z_score:.2f}.")
            final_report = {
                "analysis_parameters": {"final_successful_zscore_threshold": round(current_z_score, 2), "spike_min_duration": spike_min_duration, **event_params},
                "coordinated_transition_events": sorted(found_transitions, key=lambda x:x[0]['transition_midpoint_frame']),
                "coordinated_sustained_spike_events": sorted(found_spikes, key=lambda x:x[0]['start_frame'])
            }
            break
        else:
            logging.info(f"Threshold {current_z_score:.2f} did not yield both event types (Found {len(found_transitions)} transitions, {len(found_spikes)} sustained spikes). Decrementing.")
            current_z_score -= search_step_z

    if not final_report:
        logging.warning("Search complete. No Z-score in the given range yielded coordinated events of both types.")
        final_report = {"analysis_parameters": {"final_successful_zscore_threshold": "N/A", "spike_min_duration": spike_min_duration, **event_params}, "coordinated_transition_events": [], "coordinated_sustained_spike_events": []}
    
    with open(output_filepath, 'w') as f: json.dump(final_report, f, indent=4)
        
    logging.info("--- Dielectric Event Detection Complete ---")
    logging.info(f"Found {len(final_report['coordinated_transition_events'])} coordinated transition events.")
    logging.info(f"Found {len(final_report['coordinated_sustained_spike_events'])} coordinated sustained spike events.")
    logging.info(f"Event report saved to: {output_filepath}")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    config_path = sys.argv[1] if len(sys.argv) > 1 else "../config.yaml"
    if not os.path.exists(config_path): logging.error(f"FATAL: Config not found at '{config_path}'"); sys.exit(1)
    with open(config_path, 'r') as f: config = yaml.safe_load(f)
    detect_dielectric_events(config)
