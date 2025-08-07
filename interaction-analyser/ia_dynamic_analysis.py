# --- SCRIPT: ia_summarize_dynamics.py (Final Version with Availability Analysis) ---
import os
import sys
import json
import yaml
import numpy as np
from collections import defaultdict

def analyze_temporal_behavior(interaction_timeline, total_frames):
    """Analyzes a list of frames to find 'formed'/'broken' or 'saturated'/'available' regimes."""
    if not interaction_timeline:
        state_if_empty = "available" if isinstance(interaction_timeline, list) else "broken"
        return [{"state": state_if_empty, "start_frame": 0, "end_frame": total_frames - 1}]
        
    state_array = np.zeros(total_frames, dtype=int)
    for frame_index in interaction_timeline: state_array[frame_index] = 1

    if isinstance(interaction_timeline, dict):
        state_on, state_off = "saturated", "available"
    else:
        state_on, state_off = "formed", "broken"

    regimes, current_state, start_frame = [], state_array[0], 0
    for i in range(1, total_frames):
        if state_array[i] != current_state:
            regimes.append({"state": state_on if current_state == 1 else state_off, "start_frame": start_frame, "end_frame": i - 1})
            current_state, start_frame = state_array[i], i
    regimes.append({"state": state_on if current_state == 1 else state_off, "start_frame": start_frame, "end_frame": total_frames - 1})
    return regimes


def detect_interaction_swaps(residue_profile, total_frames):
    """Detects if a residue swaps partners for the same interaction type."""
    swaps, partners_by_type = [], defaultdict(list)
    for partner_data in residue_profile['partners']:
        partners_by_type[partner_data['interaction']].append(partner_data)
    for interaction_type, partners in partners_by_type.items():
        if len(partners) < 2: continue
        timelines = {}
        for p in partners:
            timeline = np.zeros(total_frames, dtype=int)
            for regime in p['temporal_behavior']:
                if regime['state'] == 'formed': timeline[regime['start_frame']:regime['end_frame'] + 1] = 1
            timelines[p['partner']] = timeline
        partner_names = list(timelines.keys())
        for i in range(total_frames - 1):
            for j in range(len(partner_names)):
                for k in range(j + 1, len(partner_names)):
                    p1_name, p2_name = partner_names[j], partner_names[k]
                    p1_timeline, p2_timeline = timelines[p1_name], timelines[p2_name]
                    if p1_timeline[i] == 1 and p1_timeline[i+1] == 0 and p2_timeline[i] == 0 and p2_timeline[i+1] == 1:
                        swaps.append({"swap_frame": i + 1, "interaction_type": interaction_type, "partner_out": p1_name, "partner_in": p2_name})
                    elif p2_timeline[i] == 1 and p2_timeline[i+1] == 0 and p1_timeline[i] == 0 and p1_timeline[i+1] == 1:
                        swaps.append({"swap_frame": i + 1, "interaction_type": interaction_type, "partner_out": p2_name, "partner_in": p1_name})
    return sorted(swaps, key=lambda x: x['swap_frame'])

# +++ FIX #1: RENAMED THIS FUNCTION TO MATCH WHAT MAIN.PY EXPECTS +++
def run_dynamic_interaction_analysis(config):
    """
    Analyzes single-frame interaction JSONs to produce a trajectory-level
    summary of persistence, roles, stats, profiles, and residue availability.
    """
    # --- Configuration & Data Loading ---
    # This logic assumes the structure passed by the refactored main.py is different
    # and needs to be handled correctly for standalone runs.
    # The main.py call might just pass the master 'config' object.
    if 'dynamic_interaction_analysis' in config:
        # This block is for when called from a well-structured main.py
        d_config = config['dynamic_interaction_analysis']
        input_dir = d_config['input_directory']
        output_summary_path = d_config['output_file']
        pillar_threshold = d_config.get('persistence_pillar_threshold', 0.90)
        transient_threshold = d_config.get('persistence_transient_threshold', 0.10)
    else:
        # This block is for direct calls with the master config
        run_dir = os.path.join(config['output_root_directory'], config['run_prefix'])
        input_dir = os.path.join(run_dir, config['interaction_analysis_dir_name'])
        dynamic_interaction_dir = os.path.join(run_dir, config.get('dynamic_interaction_dir_name', 'dynamic_interaction_results'))
        if not os.path.exists(dynamic_interaction_dir): os.makedirs(dynamic_interaction_dir)
        output_summary_path = os.path.join(dynamic_interaction_dir, "interaction_summary.json")
        interaction_config = config.get('interaction_analysis', {})
        pillar_threshold = interaction_config.get('persistence_pillar_threshold', 0.90)
        transient_threshold = interaction_config.get('persistence_transient_threshold', 0.10)

    print("--- Interaction Dynamics Summary, Profiling & Availability Analysis ---")
    json_files = sorted([f for f in os.listdir(input_dir) if f.endswith("_interactions.json")])
    if not json_files: print(f"Error: No '*_interactions.json' files found in {input_dir}."); return
    total_frames = len(json_files)
    
    interaction_stats = defaultdict(lambda: {'distances': [], 'angles': [], 'timeline': [], 'type': 'Unknown'})
    all_protein_residues = set()
    saturated_residues_per_frame = defaultdict(set)

    print(f"Found {total_frames} frames to analyze...")
    for frame_index, file_name in enumerate(json_files):
        file_path = os.path.join(input_dir, file_name)
        seen_in_this_frame = set()
        with open(file_path, 'r') as f:
            data = json.load(f)
            for interaction in data.get("interactions", []):
                if not isinstance(interaction.get('res1'), dict) or not isinstance(interaction.get('res2'), dict): continue
                res1, res2 = interaction['res1'], interaction['res2']
                res1_id = f"{res1.get('name', 'UNK')}{res1.get('id', 0)}"
                res2_id = f"{res2.get('name', 'UNK')}{res2.get('id', 0)}"
                
                all_protein_residues.add(res1_id); all_protein_residues.add(res2_id)
                saturated_residues_per_frame[frame_index].add(res1_id)
                saturated_residues_per_frame[frame_index].add(res2_id)
                
                interaction_key = tuple(sorted((res1_id, res2_id)))
                base_type = interaction.get('type', 'Unknown'); subtype = interaction.get('subtype')
                interaction_stats[interaction_key]['type'] = f"{base_type} ({subtype})" if subtype else base_type
                if 'distance' in interaction: interaction_stats[interaction_key]['distances'].append(interaction['distance'])
                if 'angle' in interaction and interaction['angle'] is not None: interaction_stats[interaction_key]['angles'].append(interaction['angle'])
                if interaction_key not in seen_in_this_frame:
                    interaction_stats[interaction_key]['timeline'].append(frame_index)
                    seen_in_this_frame.add(interaction_key)

    summary = {"analysis_summary": {"total_frames_analyzed": total_frames, "total_unique_interactions": len(interaction_stats)}, "structural_pillars": [], "dynamic_latches": [], "transient_encounters": []}
    for interaction_key, stats in interaction_stats.items():
        frame_count = len(stats['timeline']); persistence_fraction = frame_count / total_frames
        record = {"interaction": stats['type'], "residues": list(interaction_key), "persistence": f"{persistence_fraction:.1%}", "raw_persistence": round(persistence_fraction, 4)}
        if stats['distances']: record['average_distance'] = round(np.mean(stats['distances']), 2); record['distance_std_dev'] = round(np.std(stats['distances']), 2)
        if stats['angles']: record['average_angle'] = round(np.mean(stats['angles']), 2); record['angle_std_dev'] = round(np.std(stats['angles']), 2)
        record['temporal_behavior'] = analyze_temporal_behavior(stats['timeline'], total_frames)
        if persistence_fraction >= pillar_threshold: summary["structural_pillars"].append(record)
        elif persistence_fraction < transient_threshold: summary["transient_encounters"].append(record)
        else: summary["dynamic_latches"].append(record)
    for key in summary:
        if isinstance(summary[key], list): summary[key] = sorted(summary[key], key=lambda x: -x['raw_persistence'])

    residue_profiles = defaultdict(lambda: {'partners': []})
    all_interactions = summary['structural_pillars'] + summary['dynamic_latches'] + summary['transient_encounters']
    for interaction_data in all_interactions:
        res1_id, res2_id = interaction_data['residues'][0], interaction_data['residues'][1]
        p1_data = interaction_data.copy(); p1_data['partner'] = res2_id; del p1_data['residues']; residue_profiles[res1_id]['partners'].append(p1_data)
        p2_data = interaction_data.copy(); p2_data['partner'] = res1_id; del p2_data['residues']; residue_profiles[res2_id]['partners'].append(p2_data)
    for res_id, profile in residue_profiles.items():
        profile['total_partners'] = len(profile['partners'])
        profile['interaction_swaps'] = detect_interaction_swaps(profile, total_frames)
    summary['residue_interaction_profiles'] = dict(sorted(residue_profiles.items()))

    residue_availability = {}
    for res_id in sorted(list(all_protein_residues)):
        saturated_timeline = [i for i in range(total_frames) if res_id in saturated_residues_per_frame[i]]
        residue_availability[res_id] = analyze_temporal_behavior(saturated_timeline, total_frames)
    summary['residue_availability'] = residue_availability

    with open(output_summary_path, 'w') as f: json.dump(summary, f, indent=4)
    print(f"\nSuccessfully generated final summary with availability analysis!")
    print(f"LLM-ready summary saved to: {output_summary_path}")

if __name__ == '__main__':
    if len(sys.argv) != 2: print("Usage: python ia_dynamic_analysis.py /path/to/your/config.yaml"); sys.exit(1)
    config_path = sys.argv[1]
    if not os.path.exists(config_path): print(f"Error: Config file not found at '{config_path}'"); sys.exit(1)
    with open(config_path, 'r') as f: config = yaml.safe_load(f)
    # +++ FIX #2: UPDATED THE STANDALONE CALL TO MATCH THE NEW FUNCTION NAME +++
    run_dynamic_interaction_analysis(config)
