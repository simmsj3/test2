
import os
import json
import pandas as pd
import numpy as np
from collections import Counter

def generate_llm_summary(csv_directory, output_path):
    """
    Analyzes secondary structure and mesostate dynamics to generate a detailed
    summary for a large language model.
    """
    ss_path = f"{csv_directory}/secondary_structure_dynamics.csv"
    meso_path = f"{csv_directory}/mesostate_dynamics.csv"
    first_json_file = os.path.join(csv_directory, "file00000_cleaned_scwrl_ss.json")

    try:
        ss_dynamics = pd.read_csv(ss_path, index_col='residue_number')
        meso_dynamics = pd.read_csv(meso_path, index_col='residue_number')
        
        # Load residue names from the first JSON file
        with open(first_json_file, 'r') as f:
            first_frame_data = json.load(f)
        
        residue_map = {}
        for chain_id, residues in first_frame_data.items():
            for residue in residues:
                residue_map[residue['residue_number']] = residue['residue_name']

    except FileNotFoundError as e:
        print(f"Error: Could not find input file: {e.filename}")
        return

    total_frames = len(ss_dynamics.columns)
    total_residues = len(ss_dynamics)

    # Calculate dominant secondary structure and mesostate for each residue
    dominant_ss = ss_dynamics.mode(axis=1)[0]
    dominant_meso = meso_dynamics.mode(axis=1)[0]

    # --- 1. Global Summary ---
    all_ss = ss_dynamics.values.flatten()
    ss_counts = Counter(all_ss)
    dominant_structure = ss_counts.most_common(1)[0][0]
    average_composition = {k: round(v / len(all_ss) * 100, 2) for k, v in ss_counts.items()}

    # --- 2. Stability and Flexibility Analysis ---
    ss_transitions = ss_dynamics.ne(ss_dynamics.shift(axis=1)).sum(axis=1)
    flexibility_score = (ss_transitions / (total_frames - 1)).round(3)

    # Identify stable vs. dynamic residues
    stable_residues_ids = flexibility_score[flexibility_score <= 0.05].index.tolist()
    dynamic_residues_ids = flexibility_score[flexibility_score > 0.5].index.tolist()

    def group_contiguous_detailed(residue_ids, residue_map, dominant_ss, dominant_meso):
        if not residue_ids: return []
        groups = []
        current_group_details = []

        for i in range(len(residue_ids)):
            res_id = residue_ids[i]
            res_name = residue_map.get(res_id, 'UNK') # Get residue name, default to UNK
            dom_ss = dominant_ss.get(res_id, 'N/A')
            dom_meso = dominant_meso.get(res_id, 'N/A')

            residue_detail = {
                "residue_id": res_id,
                "residue_name": res_name,
                "dominant_secondary_structure": dom_ss,
                "dominant_mesostate": dom_meso
            }

            if not current_group_details:
                current_group_details.append(residue_detail)
            elif res_id == current_group_details[-1]["residue_id"] + 1:
                current_group_details.append(residue_detail)
            else:
                groups.append({
                    "residue_range": f"{current_group_details[0]['residue_id']}-{current_group_details[-1]['residue_id']}" if len(current_group_details) > 1 else str(current_group_details[0]['residue_id']),
                    "residues": current_group_details
                })
                current_group_details = [residue_detail]
        
        if current_group_details:
            groups.append({
                "residue_range": f"{current_group_details[0]['residue_id']}-{current_group_details[-1]['residue_id']}" if len(current_group_details) > 1 else str(current_group_details[0]['residue_id']),
                "residues": current_group_details
            })
        return groups

    stable_core_regions = group_contiguous_detailed(stable_residues_ids, residue_map, dominant_ss, dominant_meso)
    highly_dynamic_regions = group_contiguous_detailed(dynamic_residues_ids, residue_map, dominant_ss, dominant_meso)

    # --- 3. Mesostate Insights ---
    meso_stability = meso_dynamics.apply(lambda row: row.value_counts(normalize=True), axis=1).fillna(0)
    
    # a) Completely stable mesostates (100% in one state)
    completely_stable_residues = []
    for res_id in meso_stability[meso_stability.max(axis=1) == 1.0].index.tolist():
        completely_stable_residues.append({
            "residue_id": res_id,
            "residue_name": residue_map.get(res_id, 'UNK'),
            "mesostate": meso_dynamics.loc[res_id].iloc[0], # Get the single mesostate
            "dominant_secondary_structure": dominant_ss.get(res_id, 'N/A') # Add dominant SS
        })

    # b) Mostly stable (dominant state > 80%, but not 100%, and other states appear > 1 frame)
    mostly_stable_candidates = meso_stability[(meso_stability.max(axis=1) > 0.8) & (meso_stability.max(axis=1) < 1.0)]
    mostly_stable_residues = []
    for res_id in mostly_stable_candidates.index:
        counts = meso_dynamics.loc[res_id].value_counts()
        dominant_state = counts.idxmax()
        dominant_occupancy = round(meso_stability.loc[res_id].max(), 2)
        
        minority_states_counts = {k: v for k, v in counts.items() if k != dominant_state}
        
        # Check if any minority state appears more than once
        if any(count > 1 for count in minority_states_counts.values()):
            mostly_stable_residues.append({
                "residue_id": res_id,
                "residue_name": residue_map.get(res_id, 'UNK'),
                "dominant_state": dominant_state,
                "dominant_occupancy": dominant_occupancy,
                "minority_states": minority_states_counts,
                "dominant_secondary_structure": dominant_ss.get(res_id, 'N/A') # Add dominant SS
            })

    # c) Mostly dynamic (dominant state between 20% and 80%)
    mostly_dynamic_candidates = meso_stability[(meso_stability.max(axis=1) > 0.2) & (meso_stability.max(axis=1) <= 0.8)]
    mostly_dynamic_residues = []
    for res_id in mostly_dynamic_candidates.index:
        counts = meso_dynamics.loc[res_id].value_counts()
        dominant_state = counts.idxmax()
        dominant_occupancy = round(meso_stability.loc[res_id].max(), 2)
        mostly_dynamic_residues.append({
            "residue_id": res_id,
            "residue_name": residue_map.get(res_id, 'UNK'),
            "dominant_state": dominant_state,
            "dominant_occupancy": dominant_occupancy,
            "all_mesostates_occupancy": {k: round(v, 2) for k, v in meso_stability.loc[res_id].items() if v > 0},
            "dominant_secondary_structure": dominant_ss.get(res_id, 'N/A')
        })

    # d) Completely dynamic (max dominant state <= 20%)
    complete_dynamic_candidates = meso_stability[meso_stability.max(axis=1) <= 0.2]
    complete_dynamic_residues = []
    for res_id in complete_dynamic_candidates.index:
        complete_dynamic_residues.append({
            "residue_id": res_id,
            "residue_name": residue_map.get(res_id, 'UNK'),
            "all_mesostates_occupancy": {k: round(v, 2) for k, v in meso_stability.loc[res_id].items() if v > 0},
            "dominant_secondary_structure": dominant_ss.get(res_id, 'N/A')
        })

    # --- 4. Significant Events (Heuristic) ---
    # Detects a change in a block of at least 4 residues that persists for at least 3 frames
    events = []
    for i in range(total_frames - 3):
        window = ss_dynamics.iloc[:, i:i+4]
        
        # Find where the state in the first frame is different from the state in the next three
        change_mask = (window.iloc[:, 0] != window.iloc[:, 1]) & \
                      (window.iloc[:, 1] == window.iloc[:, 2]) & \
                      (window.iloc[:, 2] == window.iloc[:, 3])
        
        changed_residues_ids = change_mask[change_mask].index.tolist()
        
        for res_id in changed_residues_ids:
            # To get the 'from_structure' and 'to_structure' for the specific residue
            from_ss = window.loc[res_id, window.columns[0]]
            to_ss = window.loc[res_id, window.columns[1]]

            events.append({
                "residue_id": res_id,
                "residue_name": residue_map.get(res_id, 'UNK'),
                "event_type": "Conformational Switch",
                "frame_of_change": i + 1,
                "from_structure": from_ss,
                "to_structure": to_ss,
                "dominant_mesostate": dominant_meso.get(res_id, 'N/A') # Add dominant mesostate
            })
    
    # Refine events to group contiguous residues and ensure block size
    grouped_events = []
    # Sort events by residue_id and frame_of_change to facilitate grouping
    events.sort(key=lambda x: (x['residue_id'], x['frame_of_change']))

    current_event_group = []
    for event in events:
        if not current_event_group:
            current_event_group.append(event)
        else:
            last_event = current_event_group[-1]
            # Check if current event is contiguous in residue_id and same frame_of_change
            if event['frame_of_change'] == last_event['frame_of_change'] and \
               event['residue_id'] == last_event['residue_id'] + 1 and \
               event['from_structure'] == last_event['from_structure'] and \
               event['to_structure'] == last_event['to_structure']:
                current_event_group.append(event)
            else:
                # If the group is large enough, add it to grouped_events
                if len(current_event_group) >= 4: # Minimum block size of 4 residues
                    grouped_events.append({
                        "event_type": "Conformational Switch",
                        "residue_range": f"{current_event_group[0]['residue_id']}-{current_event_group[-1]['residue_id']}",
                        "residues": [
                            {
                                "residue_id": e['residue_id'],
                                "residue_name": e['residue_name'],
                                "dominant_mesostate": e['dominant_mesostate']
                            } for e in current_event_group
                        ],
                        "frame_of_change": current_event_group[0]['frame_of_change'],
                        "from_structure": current_event_group[0]['from_structure'],
                        "to_structure": current_event_group[0]['to_structure']
                    })
                current_event_group = [event]
    
    # Add the last group if it's large enough
    if current_event_group and len(current_event_group) >= 4:
        grouped_events.append({
            "event_type": "Conformational Switch",
            "residue_range": f"{current_event_group[0]['residue_id']}-{current_event_group[-1]['residue_id']}",
            "residues": [
                {
                    "residue_id": e['residue_id'],
                    "residue_name": e['residue_name'],
                    "dominant_mesostate": e['dominant_mesostate']
                } for e in current_event_group
            ],
            "frame_of_change": current_event_group[0]['frame_of_change'],
            "from_structure": current_event_group[0]['from_structure'],
            "to_structure": current_event_group[0]['to_structure']
        })
    events = grouped_events # Update events with the grouped ones

    # --- 5. Assemble Summary ---
    summary = {
        "analysis_metadata": {
            "total_frames": total_frames,
            "total_residues": total_residues,
            "ss_data_source": ss_path,
            "meso_data_source": meso_path
        },
        "global_summary": {
            "dominant_structure": dominant_structure,
            "average_composition_percent": average_composition
        },
        "structural_stability_analysis": {
            "stable_core_regions": stable_core_regions,
            "highly_dynamic_regions": highly_dynamic_regions
        },
        "significant_conformational_events": events,
        "mesostate_insights": {
            "completely_stable_residues": completely_stable_residues,
            "mostly_stable_residues": mostly_stable_residues,
            "mostly_dynamic_residues": mostly_dynamic_residues,
            "complete_dynamic_residues": complete_dynamic_residues
        }
    }

    # --- 6. Save JSON ---
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"LLM summary saved to {output_path}")

if __name__ == '__main__':
    # This allows the script to be run standalone for testing
    json_dir = "/home/jsimms/linux/agent-toolsv2/combined/analysis_output/protein_dynamics_run/secondary_structure_results"
    output_file = f"{json_dir}/llm_summary.json"
    generate_llm_summary(json_dir, output_file)
