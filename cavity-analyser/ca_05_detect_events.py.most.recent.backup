import os
import sys
import json
import yaml
import logging
from collections import defaultdict
import numpy as np

# --- Static Data & Helper Functions (No changes here) ---
AMINO_ACID_PROPERTIES = {
    'ALA': 'hydrophobic', 'VAL': 'hydrophobic', 'LEU': 'hydrophobic', 'ILE': 'hydrophobic', 'MET': 'hydrophobic', 'PHE': 'hydrophobic', 'TRP': 'hydrophobic', 'PRO': 'hydrophobic', 'GLY': 'neutral', 'SER': 'polar', 'THR': 'polar', 'CYS': 'polar', 'ASN': 'polar', 'GLN': 'polar', 'TYR': 'polar', 'ASP': 'charged_negative', 'GLU': 'charged_negative', 'LYS': 'charged_positive', 'ARG': 'charged_positive', 'HIS': 'charged_positive'
}
def setup_logging(log_path):
    log_dir = os.path.dirname(log_path); os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler(sys.stdout)], force=True)
def analyze_track_residues(track_data, config):
    if not track_data: return {}
    total_frames, residue_counts, all_unique_residues = len(track_data), defaultdict(int), set()
    for frame in track_data:
        for residue in frame.get('contacting_residues', []): residue_counts[residue] += 1; all_unique_residues.add(residue)
    core_thresh, transient_thresh = config.get('event_core_residue_threshold', 0.90), config.get('event_transient_residue_threshold', 0.10)
    roles = {'core': [], 'dynamic': [], 'transient': []}
    for res, count in residue_counts.items():
        occupancy = count / total_frames
        if occupancy >= core_thresh: roles['core'].append(res)
        elif occupancy < transient_thresh: roles['transient'].append(res)
        else: roles['dynamic'].append(res)
    property_counts = defaultdict(int)
    for res in all_unique_residues: property_counts[AMINO_ACID_PROPERTIES.get(res.split('-')[0], 'unknown')] += 1
    total_res_count = len(all_unique_residues)
    avg_comp = {prop: f"{(count / total_res_count * 100):.1f}%" for prop, count in property_counts.items()}
    return {"total_frames": total_frames, "unique_lining_residues_count": total_res_count, "role_classification": {k: sorted(v) for k, v in roles.items()}, "average_lining_composition": avg_comp}
def filter_and_summarize_events(raw_events, min_duration):
    logging.info(f"--- Filtering for Maintained & Significant Events (min duration >= {min_duration} frames) ---")
    event_types_to_filter = ["Absolute Volume Exceeded", "Rapid Opening", "Rapid Closing", "High Residue Turnover"]
    significant_event_types = ["Major Opening Event", "Major Closing Event", "Shape Change (Elongation/Irregular)", "Shape Change (Compaction/Spherical)", "Lining Stability Change", "Sustained Opening Trend", "Sustained Closing Trend"]
    maintained_events = [e for e in raw_events if e['event_type'] in significant_event_types]
    grouped_events = defaultdict(list)
    for event in raw_events:
        if event['event_type'] in event_types_to_filter: grouped_events[(event['track_id'], event['event_type'])].append(event)
    for (track_id, event_type), events in grouped_events.items():
        if len(events) < min_duration: continue
        events.sort(key=lambda x: x['frame'])
        current_streak = [events[0]]
        for i in range(1, len(events)):
            if events[i]['frame'] == current_streak[-1]['frame'] + 1: current_streak.append(events[i])
            else:
                if len(current_streak) >= min_duration:
                    start_event, end_event = current_streak[0], current_streak[-1]
                    values = [e.get('value', 0) for e in current_streak]
                    maintained_events.append({"track_id": track_id, "event_type": f"Maintained {event_type}", "start_frame": start_event['frame'], "end_frame": end_event['frame'], "duration_frames": len(current_streak), "details": f"Event persisted from {start_event['frame']} to {end_event['frame']}.", "statistics": {"average_value": f"{np.mean(values):.2f}", "peak_value": f"{np.max(values):.2f}", "min_value": f"{np.min(values):.2f}"}})
                current_streak = [events[i]]
        if len(current_streak) >= min_duration:
            start_event, end_event = current_streak[0], current_streak[-1]
            values = [e.get('value', 0) for e in current_streak]
            maintained_events.append({"track_id": track_id, "event_type": f"Maintained {event_type}", "start_frame": start_event['frame'], "end_frame": end_event['frame'], "duration_frames": len(current_streak), "details": f"Event persisted from {start_event['frame']} to {end_event['frame']}.", "statistics": {"average_value": f"{np.mean(values):.2f}", "peak_value": f"{np.max(values):.2f}", "min_value": f"{np.min(values):.2f}"}})
    sorted_maintained = sorted(maintained_events, key=lambda x: x.get('start_frame') or x.get('frame'))
    logging.info(f"Generated a summary of {len(sorted_maintained)} maintained and significant events.")
    return sorted_maintained
def detect_trends_in_window(frames, volumes, window_size, trend_threshold):
    trend_events = []
    for i in range(len(volumes) - window_size):
        total_change = volumes[i + window_size] - volumes[i]
        event_frame = int(frames[i + window_size // 2])
        if total_change > trend_threshold: trend_events.append({"frame": event_frame, "event_type": "Sustained Opening Trend", "details": f"Volume increased by {total_change:.0f} Å³ over {window_size} frames."})
        elif total_change < -trend_threshold: trend_events.append({"frame": event_frame, "event_type": "Sustained Closing Trend", "details": f"Volume decreased by {abs(total_change):.0f} Å³ over {window_size} frames."})
    return trend_events

# +++ FIX #1: RENAMED THIS FUNCTION TO MATCH WHAT MAIN.PY EXPECTS +++
def detect_events(config):
    """Main function to run all event detection and summary analysis."""
    if 'cavity_analysis_dir_name' in config:
        run_dir = os.path.join(config['output_root_directory'], config['run_prefix'])
        data_dir = os.path.join(run_dir, config['cavity_analysis_dir_name'])
    else: data_dir = config['output_root_directory']; run_dir = os.path.dirname(data_dir)
    log_dir, detailed_path, maintained_path = os.path.join(run_dir, "logs"), os.path.join(run_dir, "events_report_detailed.json"), os.path.join(run_dir, "events_report_maintained.json")
    setup_logging(os.path.join(log_dir, "05_event_detection.log"))
    input_path = next((p for p in [os.path.join(data_dir, f) for f in ["stitched_cavities_analysis.json", "tracked_cavities_analysis.json"]] if os.path.exists(p)), None)
    if not input_path: logging.error(f"FATAL: No analysis data file in {data_dir}"); sys.exit(1)
    logging.info(f"--- Phase 5: Combined Event & Summary Detection ---\nUsing data source: {input_path}")
    with open(input_path, 'r') as f: all_tracks = json.load(f)

    cfg = config.get('cavity_analysis', {})
    min_abs_vol = cfg.get('event_min_absolute_volume', 3000.0); min_rel_change = cfg.get('event_min_relative_change', 0.5); min_turnover_total = cfg.get('event_min_residue_turnover', 8); min_duration = cfg.get('event_min_duration', 3)
    vol_grad_thresh = cfg.get('event_volume_change_threshold_A3', 500.0); turnover_thresh = cfg.get('event_min_residue_turnover', 8); rg_std_thresh = cfg.get('event_rg_std_dev_threshold', 2.0); stability_change_thresh = cfg.get('event_stability_change_threshold', 4.0)
    trend_window = cfg.get('event_trend_window_size', 5); trend_thresh = cfg.get('event_trend_total_change_A3', 1500.0)
    
    raw_events, track_summaries = [], {}
    for track_id, track_data in all_tracks.items():
        track_summaries[track_id] = analyze_track_residues(track_data, cfg)
        if len(track_data) < trend_window: continue
        
        frames = np.array([d['frame'] for d in track_data]); volumes = np.array([d.get('volume_A3', 0) for d in track_data]); rgs = np.array([d.get('radius_of_gyration_A', 0) for d in track_data])
        residue_sets = [set(d.get('contacting_residues', [])) for d in track_data]
        n_added = np.array([0] + [len(residue_sets[i] - residue_sets[i-1]) for i in range(1, len(residue_sets))]); n_removed = np.array([0] + [len(residue_sets[i-1] - residue_sets[i]) for i in range(1, len(residue_sets))]); n_constant = np.array([len(residue_sets[0])] + [len(residue_sets[i-1].intersection(residue_sets[i])) for i in range(1, len(residue_sets))])
        vol_grad, rg_grad = np.gradient(volumes), np.gradient(rgs)
        rg_grad_std = np.std(rg_grad) if np.std(rg_grad) > 1e-9 else float('inf')

        trend_events = detect_trends_in_window(frames, volumes, trend_window, trend_thresh)
        for event in trend_events: event["track_id"] = track_id; raw_events.append(event)
        
        midpoint = len(n_constant) // 2
        if midpoint > 2 and abs(np.mean(n_constant[:midpoint]) - np.mean(n_constant[midpoint:])) > stability_change_thresh:
            change_type = "less stable" if np.mean(n_constant[midpoint:]) < np.mean(n_constant[:midpoint]) else "more stable"
            raw_events.append({"track_id": track_id, "frame": int(frames[midpoint]), "event_type": "Lining Stability Change", "details": f"Lining became {change_type}."})

        for i, frame_num in enumerate(frames):
            if volumes[i] > min_abs_vol: raw_events.append({"track_id": track_id, "frame": int(frame_num), "event_type": "Absolute Volume Exceeded", "value": float(volumes[i]), "details": f"Volume={volumes[i]:.2f} Å³"})
            if i > 0 and volumes[i-1] > 1e-6 and abs((volumes[i] - volumes[i-1]) / volumes[i-1]) > min_rel_change:
                rel_change = (volumes[i] - volumes[i-1]) / volumes[i-1]
                raw_events.append({"track_id": track_id, "frame": int(frame_num), "event_type": "Rapid Opening" if rel_change > 0 else "Rapid Closing", "value": float(rel_change * 100), "details": f"Change={rel_change*100:+.1f}%"})
            if i > 0 and (n_added[i] + n_removed[i]) >= min_turnover_total: raw_events.append({"track_id": track_id, "frame": int(frame_num), "event_type": "High Residue Turnover", "value": int(n_added[i] + n_removed[i]), "details": f"Turnover={int(n_added[i] + n_removed[i])} residues"})
            
            event = None
            if vol_grad[i] > vol_grad_thresh and n_added[i] > turnover_thresh:
                event = {"event_type": "Major Opening Event", "details": f"Volume gradient={vol_grad[i]:.0f} Å³/frame."}
                added_res = sorted(list(residue_sets[i] - residue_sets[i-1])); event['key_players'] = {"residues_added": added_res, "count": len(added_res)}
                if rg_grad[i] > 0: event['shape_correlation'] = "Accompanied by an increase in Rg, suggesting an elongating motion."
                else: event['shape_correlation'] = "Accompanied by a decrease in Rg, suggesting a compacting motion."
            elif vol_grad[i] < -vol_grad_thresh and n_removed[i] > turnover_thresh:
                event = {"event_type": "Major Closing Event", "details": f"Volume gradient={vol_grad[i]:.0f} Å³/frame."}
                removed_res = sorted(list(residue_sets[i-1] - residue_sets[i])); event['key_players'] = {"residues_removed": removed_res, "count": len(removed_res)}
                if rg_grad[i] < 0: event['shape_correlation'] = "Accompanied by a decrease in Rg, suggesting a compaction or collapse."
                else: event['shape_correlation'] = "Accompanied by an increase in Rg, suggesting an irregular closing motion."
            elif abs(rg_grad[i]) > rg_std_thresh * rg_grad_std and abs(vol_grad[i]) < (vol_grad_thresh / 2):
                change_type = "Elongation/Irregular" if rg_grad[i] > 0 else "Compaction/Spherical"
                event = {"event_type": f"Shape Change ({change_type})", "details": f"Rg gradient={rg_grad[i]:.2f} Å/frame with stable volume."}

            if event:
                event['track_id'] = track_id; event['frame'] = int(frame_num); raw_events.append(event)

    sorted_raw_events = sorted(raw_events, key=lambda x: (x['frame'], x['track_id']))
    logging.info(f"--- Raw Event Detection Complete ---\nFound a total of {len(sorted_raw_events)} raw event instances.")
    with open(detailed_path, 'w') as f: json.dump(sorted_raw_events, f, indent=4)
    logging.info(f"Full detailed event report saved to: {detailed_path}")

    maintained_events = filter_and_summarize_events(raw_events, min_duration)
    final_report = {"events": maintained_events, "track_summaries": track_summaries}
    with open(maintained_path, 'w') as f: json.dump(final_report, f, indent=4)
    logging.info(f"Comprehensive summary report (Enriched Events & Residue Analysis) saved to: {maintained_path}")
    logging.info("--- Phase 5 Complete ---")

if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml";
    if not os.path.exists(config_path): print(f"Error: Config not found at '{config_path}'"); sys.exit(1)
    with open(config_path, 'r') as f: config = yaml.safe_load(f)
    # +++ FIX #2: UPDATED THE STANDALONE CALL TO MATCH THE NEW FUNCTION NAME +++
    detect_events(config)
