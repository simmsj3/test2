
import os
import json
import glob
import logging
import argparse
import yaml
from collections import defaultdict
import numpy as np

def summarize_contact_dynamics(config):
    """Analyzes a series of per-frame contact maps to generate a dynamic summary."""
    analysis_run_dir = os.path.join(config['output_root_directory'], config['run_prefix'])
    input_dir = os.path.join(analysis_run_dir, config['contact_map_analysis_dir_name'])
    output_summary_file = os.path.join(input_dir, "contact_dynamics_summary.json")

    logging.info("--- Starting Contact Dynamics Summary ---")
    logging.info(f"Reading per-frame contact data from: {input_dir}")

    json_files = sorted(glob.glob(os.path.join(input_dir, "*_contact_map.json")))
    if not json_files:
        logging.error(f"No contact map JSON files found in {input_dir}. Aborting summary.")
        return

    total_frames = len(json_files)
    logging.info(f"Found {total_frames} frames to analyze.")

    # { (res1, res2): { type: [frame_indices], strength: [frame_indices], distances: [d1, d2...] } }
    interaction_history = defaultdict(lambda: {
        'type_counts': defaultdict(int),
        'strength_counts': defaultdict(int),
        'distances': [],
        'frames_present': set()
    })

    for i, filepath in enumerate(json_files):
        try:
            with open(filepath, 'r') as f:
                contacts = json.load(f)
            
            for contact in contacts:
                # Canonical ordering of residues
                res1, res2 = sorted((contact['residue1'], contact['residue2']))
                key = (res1, res2)
                
                interaction_history[key]['type_counts'][contact['interaction_type']] += 1
                interaction_history[key]['strength_counts'][contact['strength']] += 1
                interaction_history[key]['distances'].append(contact['distance'])
                interaction_history[key]['frames_present'].add(i)

        except (json.JSONDecodeError, KeyError) as e:
            logging.warning(f"Could not process file {os.path.basename(filepath)}: {e}. Skipping.")

    # --- Process the collected history into a final summary ---
    dynamic_report = []
    gained_contacts = []
    lost_contacts = []
    flickering_contacts = []
    residue_involvement = defaultdict(lambda: {'gained': 0, 'lost': 0, 'flickering': 0, 'stable': 0})

    # Define thresholds for classification (as a fraction of total frames)
    stable_threshold = 0.80
    transient_threshold = 0.10
    start_phase_frames = int(total_frames * 0.2)
    end_phase_frames = total_frames - int(total_frames * 0.2)

    for key, data in interaction_history.items():
        res1, res2 = key
        persistence = len(data['frames_present']) / total_frames
        most_common_type = max(data['type_counts'], key=data['type_counts'].get)
        most_common_strength = max(data['strength_counts'], key=data['strength_counts'].get)
        
        entry = {
            'residue_pair': f"{res1}-{res2}",
            'most_common_type': most_common_type,
            'most_common_strength': most_common_strength,
            'persistence_fraction': round(persistence, 3),
            'distance_profile': {
                'average': round(np.mean(data['distances']), 2),
                'min': round(min(data['distances']), 2),
                'max': round(max(data['distances']), 2)
            },
            'first_seen_frame': min(data['frames_present']),
            'last_seen_frame': max(data['frames_present'])
        }
        dynamic_report.append(entry)

        # Classify contacts for the "Key Events" summary
        is_in_start_phase = any(f < start_phase_frames for f in data['frames_present'])
        is_in_end_phase = any(f > end_phase_frames for f in data['frames_present'])

        if persistence >= stable_threshold:
            # Stable contact throughout
            residue_involvement[res1]['stable'] += 1
            residue_involvement[res2]['stable'] += 1
        elif not is_in_start_phase and is_in_end_phase and persistence > transient_threshold:
            gained_contacts.append(entry)
            residue_involvement[res1]['gained'] += 1
            residue_involvement[res2]['gained'] += 1
        elif is_in_start_phase and not is_in_end_phase and persistence > transient_threshold:
            lost_contacts.append(entry)
            residue_involvement[res1]['lost'] += 1
            residue_involvement[res2]['lost'] += 1
        elif persistence <= transient_threshold:
            flickering_contacts.append(entry)
            residue_involvement[res1]['flickering'] += 1
            residue_involvement[res2]['flickering'] += 1

    # Find conformational hubs
    hub_scores = {res: data['gained'] + data['lost'] for res, data in residue_involvement.items()}
    top_hubs = sorted(hub_scores.items(), key=lambda item: item[1], reverse=True)[:15] # Top 15 hubs

    # --- Assemble the final LLM-friendly summary document ---
    llm_summary = {
        "metadata": {
            "source_directory": input_dir,
            "total_frames_analyzed": total_frames,
            "total_unique_interactions_found": len(interaction_history)
        },
        "key_events_and_hotspots": {
            "gained_stable_contacts": sorted(gained_contacts, key=lambda x: x['last_seen_frame']),
            "lost_stable_contacts": sorted(lost_contacts, key=lambda x: x['first_seen_frame'], reverse=True),
            "flickering_transient_contacts": sorted(flickering_contacts, key=lambda x: x['persistence_fraction']),
            "conformational_hubs": [{'residue': r, 'total_changes': s} for r, s in top_hubs]
        },
        "full_dynamic_contact_report": sorted(dynamic_report, key=lambda x: x['persistence_fraction'], reverse=True)
    }

    with open(output_summary_file, 'w') as f:
        json.dump(llm_summary, f, indent=4)
    
    logging.info(f"--- Contact Dynamics Summary Complete ---")
    logging.info(f"Summary report saved to: {output_summary_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarizes contact dynamics from per-frame analysis.")
    parser.add_argument("--config", required=True, help="Path to the main YAML configuration file.")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        full_config = yaml.safe_load(f)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    summarize_contact_dynamics(full_config)
