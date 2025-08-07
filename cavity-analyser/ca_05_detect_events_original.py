import os
import sys
import json
import yaml
import logging
from collections import defaultdict
from common_utils import setup_logging

def detect_events(config):
    """
    Scans final track data to find and report on scientifically interesting "events"
    based on unbiased metrics like volume change and residue turnover on the raw data.
    """
    run_dir = os.path.join(config['output_root_directory'], config['run_prefix'])
    log_dir = os.path.join(run_dir, "logs")
    output_report_path = os.path.join(run_dir, "events_report.json")

    stitched_input_path = os.path.join(run_dir, "stitched_cavities_analysis.json")
    original_input_path = os.path.join(run_dir, "tracked_cavities_analysis.json")
    input_path_to_use = None
    if os.path.exists(stitched_input_path):
        input_path_to_use = stitched_input_path
    elif os.path.exists(original_input_path):
        input_path_to_use = original_input_path
    else:
        logging.error(f"No analysis data file found. Please run phase 2 (and optionally phase 4) first.")
        sys.exit(1)

    setup_logging(os.path.join(log_dir, "05_event_detection.log"))
    logging.info("--- Phase 5: Automated Event Detection ---")
    logging.info(f"Using data source: {os.path.basename(input_path_to_use)}")

    with open(input_path_to_use, 'r') as f:
        all_tracks = json.load(f)

    min_abs_vol = config.get('event_min_absolute_volume', 99999.0)
    min_rel_change = config.get('event_min_relative_change', 1.0)
    min_turnover = config.get('event_min_residue_turnover', 100)

    logging.info(f"Absolute volume threshold set to > {min_abs_vol} Å³")
    logging.info(f"Relative volume change threshold set to > {min_rel_change*100:.1f}%")
    logging.info(f"Residue turnover threshold set to >= {min_turnover} residues")

    all_events = []

    for track_id, track_data in all_tracks.items():
        if not track_data: continue

        for i in range(len(track_data)):
            current_frame_data = track_data[i]
            frame_num = current_frame_data['frame']
            
            current_volume = current_frame_data.get('volume_A3', 0)
            if current_volume > min_abs_vol:
                all_events.append({
                    "track_id": track_id,
                    "frame": frame_num,
                    "event_type": "Absolute Volume Exceeded",
                    "details": f"Volume of {current_volume:.2f} Å³ exceeded threshold of {min_abs_vol} Å³."
                })

            if i > 0:
                prev_frame_data = track_data[i-1]

                prev_volume = prev_frame_data.get('volume_A3', 0)
                if prev_volume > 1e-6:
                    relative_change = (current_volume - prev_volume) / prev_volume
                    if abs(relative_change) > min_rel_change:
                        change_type = "Rapid Opening" if relative_change > 0 else "Rapid Closing"
                        all_events.append({
                            "track_id": track_id,
                            "frame": frame_num,
                            "event_type": change_type,
                            "details": f"Volume changed by {relative_change*100:+.1f}% from frame {prev_frame_data['frame']} to {frame_num}."
                        })

                prev_residues = set(prev_frame_data.get('contacting_residues', []))
                current_residues = set(current_frame_data.get('contacting_residues', []))
                
                residues_added = len(current_residues - prev_residues)
                residues_removed = len(prev_residues - current_residues)
                total_turnover = residues_added + residues_removed
                
                if total_turnover >= min_turnover:
                    all_events.append({
                        "track_id": track_id,
                        "frame": frame_num,
                        "event_type": "High Residue Turnover",
                        "details": f"Total residue change of {total_turnover} (added: {residues_added}, removed: {residues_removed}) met or exceeded threshold of {min_turnover}."
                    })

    sorted_events = sorted(all_events, key=lambda x: (x['frame'], x['track_id']))

    logging.info(f"--- Event Detection Summary ---")
    logging.info(f"Found a total of {len(sorted_events)} events across all tracks.")

    with open(output_report_path, 'w') as f:
        json.dump(sorted_events, f, indent=4)

    logging.info(f"Full event report saved to: {output_report_path}")
    logging.info("--- Phase 5 Complete ---")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python 05_detect_events.py /path/to/config.yaml")
        sys.exit(1)
    with open(sys.argv[1], 'r') as f:
        config = yaml.safe_load(f)
    detect_events(config)
