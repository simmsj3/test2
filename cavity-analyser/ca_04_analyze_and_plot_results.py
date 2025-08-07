import os
import sys
import json
import yaml
import logging
import textwrap
import re
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from common_utils import setup_logging

def get_residue_number(residue_id_string):
    match = re.search(r'-(\d+)-', residue_id_string)
    if match: return int(match.group(1))
    return -1

def centered_moving_average(data, window_size):
    if window_size < 3: return np.array(data)
    if window_size % 2 == 0: window_size += 1
    pad_size = window_size // 2
    padded_data = np.pad(data, (pad_size, pad_size), mode='edge')
    return np.convolve(padded_data, np.ones(window_size)/window_size, mode='valid')

def convert_residue_to_llm_format(residue_id):
    three_to_one = {'ALA':'A', 'ARG':'R', 'ASN':'N', 'ASP':'D', 'CYS':'C', 'GLU':'E', 'GLN':'Q', 'GLY':'G', 'HIS':'H', 'ILE':'I', 'LEU':'L', 'LYS':'K', 'MET':'M', 'PHE':'F', 'PRO':'P', 'SER':'S', 'THR':'T', 'TRP':'W', 'TYR':'Y', 'VAL':'V'}
    parts = residue_id.split('-')
    if len(parts) >= 2: return f"{three_to_one.get(parts[0], 'X')}{parts[1]}"
    return residue_id

def remove_transient_outliers(data, window_size=1, threshold_factor=2.0):
    """Removes short-lived spikes from a data series."""
    if window_size == 0:
        return np.array(data)
    
    data = np.array(data, dtype=float)
    smoothed_data = centered_moving_average(data, window_size=max(3, window_size * 2 + 1))
    
    residuals = np.abs(data - smoothed_data)
    mad = np.median(np.abs(residuals - np.median(residuals)))
    
    if mad == 0:
        mad = 1.4826 * np.std(residuals)
    if mad == 0: 
        return data

    outlier_mask = residuals > (threshold_factor * mad)

    cleaned_data = np.copy(data)
    for i, is_outlier in enumerate(outlier_mask):
        if is_outlier:
            j = 1
            found_replacement = False
            while True:
                if i - j >= 0 and not outlier_mask[i-j]:
                    cleaned_data[i] = cleaned_data[i-j]
                    found_replacement = True
                    break
                if i + j < len(data) and not outlier_mask[i+j]:
                    cleaned_data[i] = cleaned_data[i+j]
                    found_replacement = True
                    break
                j += 1
                if i - j < 0 and i + j >= len(data):
                    break
            if not found_replacement:
                cleaned_data[i] = smoothed_data[i]
                
    return cleaned_data

def analyze_and_plot_tracks(config):
    run_dir = os.path.join(config['output_root_directory'], config['run_prefix'])
    log_dir, plot_dir = os.path.join(run_dir, "logs"), os.path.join(run_dir, "plots")
    
    output_pdb_path = os.path.join(run_dir, "cavity_tracks_filtered.pdb")
    residue_map_path = os.path.join(run_dir, "residue_cavity_involvement_filtered.json")
    llm_track_data_path = os.path.join(run_dir, "track_data_llm.json")
    llm_residue_map_path = os.path.join(run_dir, "residue_map_llm.json")
    prompt_full_path = os.path.join(run_dir, "prompt_for_llm.txt")
    hub_report_path = os.path.join(run_dir, "hub_residue_report.txt")

    ref_pdb_path = config['align_ref_pdb']
    
    os.makedirs(plot_dir, exist_ok=True)
    setup_logging(os.path.join(log_dir, "03_analysis_and_plotting.log"))
    logging.info("--- Phase 3: Analysis and Visualization ---")

    stitched_input_path = os.path.join(run_dir, "stitched_cavities_analysis.json")
    original_input_path = os.path.join(run_dir, "tracked_cavities_analysis.json")
    input_path_to_use = stitched_input_path if os.path.exists(stitched_input_path) else original_input_path
    if not os.path.exists(input_path_to_use):
         logging.error(f"No analysis data file found. Please run phase 2 first."); sys.exit(1)
    
    logging.info(f"Using data source: {os.path.basename(input_path_to_use)}")
    with open(input_path_to_use, 'r') as f: all_tracks = json.load(f)
    
    min_lifespan = config.get('analysis_min_lifespan', 1)
    min_volume = config.get('analysis_min_volume', 0.0)
    smoothing_window = config.get('smoothing_window_size', 1)
    outlier_window = config.get('outlier_removal_window', 1)

    logging.info(f"Loaded {len(all_tracks)} total cavity tracks.")
    logging.info(f"Applying filters: Min Lifespan >= {min_lifespan} frames AND Max Volume >= {min_volume} Å³")

    filtered_tracks = {tid: tdata for tid, tdata in all_tracks.items() if tdata and len(tdata) >= min_lifespan and max(d.get('volume_A3', 0) for d in tdata) >= min_volume}

    logging.info(f"{len(filtered_tracks)} tracks remain after filtering. Proceeding with analysis.")
    if smoothing_window > 1: logging.info(f"Applying a moving average with window size: {smoothing_window}")
    
    pdb_atom_lines, atom_serial = [], 1 
    chain_ids = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"

    def natural_sort_key(s):
        return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]
    
    sorted_track_ids = sorted(filtered_tracks.keys(), key=natural_sort_key)

    for i, track_id in enumerate(sorted_track_ids):
        track_data = filtered_tracks[track_id]
        
        logging.info(f"Plotting {track_id}...")
        frames = [d['frame'] for d in track_data]
        volumes = [d['volume_A3'] for d in track_data]
        rg_values = [d.get('radius_of_gyration_A', np.nan) for d in track_data]

        res_constant, res_added, res_removed = [track_data[0]['contact_residue_count']], [0], [0]
        for j in range(1, len(track_data)):
            prev_res, curr_res = set(track_data[j-1]['contacting_residues']), set(track_data[j]['contacting_residues'])
            res_constant.append(len(prev_res.intersection(curr_res)))
            res_added.append(len(curr_res - prev_res))
            res_removed.append(len(prev_res - curr_res))

        if outlier_window > 0:
            logging.info(f"Removing transient outliers with window <= {outlier_window} frames.")
            volumes = remove_transient_outliers(volumes, window_size=outlier_window)
            rg_values = remove_transient_outliers(rg_values, window_size=outlier_window)
            res_constant = remove_transient_outliers(res_constant, window_size=outlier_window)

        smooth_volumes = centered_moving_average(volumes, smoothing_window)
        smooth_rg = centered_moving_average(rg_values, smoothing_window)
        smooth_res_constant = centered_moving_average(res_constant, smoothing_window)

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 14), sharex=True)
        fig.suptitle(f'Analysis of {track_id}', fontsize=16, y=0.98) 
        
        all_contacting_residues = set().union(*(d['contacting_residues'] for d in track_data))
        sorted_unique_residues = sorted(list(all_contacting_residues), key=get_residue_number)
        residue_string = ", ".join(sorted_unique_residues)
        wrapped_residue_text = '\n'.join(textwrap.wrap(f"Unique Contacting Residues: {residue_string}", width=120))
        ax1.set_title(wrapped_residue_text, fontsize=9, color='gray', style='italic')

        ax1.plot(frames, volumes, 'o', color='b', alpha=0.2); ax1.plot(frames, smooth_volumes, '-', color='b', linewidth=2.5, label='Volume (Smoothed)')
        ax1.set_ylabel('Volume (Å³)'); ax1.grid(True, linestyle='--', alpha=0.6); ax1.legend()

        ax2.plot(frames, rg_values, 'o', color='r', alpha=0.2); ax2.plot(frames, smooth_rg, '-', color='r', linewidth=2.5, label='Rg (Smoothed)')
        ax2.set_ylabel('Radius of Gyration (Å)'); ax2.set_title('Radius of Gyration'); ax2.grid(True, linestyle='--', alpha=0.6); ax2.legend()
        
        ax3.plot(frames, res_constant, 'o', color='g', alpha=0.2); ax3.plot(frames, smooth_res_constant, '-', color='g', linewidth=2.5, label='Constant Residues (Smoothed)')
        ax3.plot(frames, res_added, 'o-', color='orange', alpha=0.5, label='Residues Added'); ax3.plot(frames, res_removed, 'o-', color='tomato', alpha=0.5, label='Residues Removed')
        ax3.set_xlabel('Frame Number'); ax3.set_ylabel('Number of Residues'); ax3.set_title('Contacting Residue Dynamics'); ax3.legend()
        ax3.grid(True, linestyle='--', alpha=0.6)
        
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(plot_dir, f"{track_id}_analysis.png")); plt.close(fig)

        chain = chain_ids[i % len(chain_ids)]
        res_name = track_id.replace("stitched_", "S").replace("cavity_track_", "C")[:4].upper()
        
        match = re.search(r'\d+', track_id)
        res_seq_num = int(match.group()) + 1 if match else i + 1

        for d in track_data:
            x, y, z = d['aligned_centroid']
            pdb_line = (f"HETATM{atom_serial:>5}  C   {res_name:<4}{chain}{res_seq_num:>4}    "
                        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{d['frame']:6.2f}"
                        "           C  \n")
            pdb_atom_lines.append(pdb_line); atom_serial += 1

    logging.info(f"Generating summary PDB file for {len(filtered_tracks)} filtered tracks...")
    if os.path.exists(ref_pdb_path):
        with open(ref_pdb_path, 'r') as f_in, open(output_pdb_path, 'w') as f_out:
            f_out.writelines(line for line in f_in if line.startswith(('ATOM', 'TER')))
            f_out.write("TER\n"); f_out.writelines(pdb_atom_lines); f_out.write("END\n")
        logging.info(f"Successfully created: {output_pdb_path}")
    else:
        logging.error(f"Reference PDB file not found: {ref_pdb_path}. Cannot create output PDB.")

    logging.info("Generating HUMAN-READABLE residue-to-cavity involvement map...")
    residue_to_cavity_map = defaultdict(list)
    for track_id in sorted_track_ids:
        track_data = filtered_tracks[track_id]
        all_residues_in_track = set().union(*(d['contacting_residues'] for d in track_data))
        for residue_id in all_residues_in_track: residue_to_cavity_map[residue_id].append(track_id)

    final_residue_map = {}
    sorted_residue_ids = sorted(residue_to_cavity_map.keys(), key=get_residue_number)
    for residue_id in sorted_residue_ids:
        track_ids = sorted(residue_to_cavity_map[residue_id], key=natural_sort_key)
        final_residue_map[residue_id] = []
        for track_id in set(track_ids):
            frames = [d['frame'] for d in filtered_tracks[track_id]]
            final_residue_map[residue_id].append({
                "track_id": track_id, "start_frame": min(frames),
                "end_frame": max(frames), "lifespan": len(frames)})
    with open(residue_map_path, 'w') as f_json: json.dump(final_residue_map, f_json, indent=4, ensure_ascii=False)
    logging.info(f"Successfully created: {residue_map_path}")

    logging.info("Generating Hub Residue Report...")
    hub_residues = []
    for residue, track_info_list in final_residue_map.items():
        if len(track_info_list) > 1:
            track_ids = [info['track_id'] for info in track_info_list]
            hub_residues.append((residue, sorted(track_ids, key=natural_sort_key)))
    
    hub_residues.sort(key=lambda x: get_residue_number(x[0]))
    with open(hub_report_path, 'w') as f:
        f.write("--- Hub Residue Report ---\n")
        f.write("Residues found to be part of more than one distinct filtered cavity track.\n\n")
        if not hub_residues: f.write("No hub residues found in the filtered dataset.\n")
        else:
            for residue, tracks in hub_residues:
                f.write(f"Residue: {residue}\n")
                f.write(f"  - Involved in {len(tracks)} Tracks: {', '.join(tracks)}\n\n")
    logging.info(f"Successfully created Hub Residue Report: {hub_report_path}")

    logging.info("Generating LLM-OPTIMIZED data files...")
    
    llm_track_data = {}
    for track_id in sorted_track_ids:
        track_data = filtered_tracks[track_id]
        compact_track_id = track_id.replace("stitched_", "s").replace("cavity_track_", "c")
        llm_track_data[compact_track_id] = {
            "f": [d['frame'] for d in track_data],
            "v": [int(d['volume_A3']) for d in track_data],
            "rg": [int(d.get('radius_of_gyration_A', 0) * 100) for d in track_data],
            "r": [[convert_residue_to_llm_format(res) for res in d['contacting_residues']] for d in track_data]
        }
    with open(llm_track_data_path, 'w') as f_json: json.dump(llm_track_data, f_json, separators=(',', ':'), ensure_ascii=False)
    logging.info(f"Successfully created LLM track data: {llm_track_data_path}")

    llm_residue_map = {}
    for residue_id, track_info_list in final_residue_map.items():
        compact_residue_id = convert_residue_to_llm_format(residue_id)
        llm_residue_map[compact_residue_id] = [
            info['track_id'].replace("stitched_", "s").replace("cavity_track_", "c")
            for info in track_info_list
        ]
    with open(llm_residue_map_path, 'w') as f_json: json.dump(llm_residue_map, f_json, separators=(',', ':'), ensure_ascii=False)
    logging.info(f"Successfully created LLM residue map: {llm_residue_map_path}")

    logging.info("Generating combined prompt file for LLM...")
    with open(llm_track_data_path, 'r') as f: llm_track_data_content = f.read()
    with open(llm_residue_map_path, 'r') as f: llm_residue_map_content = f.read()
    prompt_template = f"""You are an expert computational biologist and data analyst... (etc.)""" # Full prompt here
    with open(prompt_full_path, 'w') as f: f.write(prompt_template)
    logging.info(f"Successfully created combined prompt file: {prompt_full_path}")

    logging.info("--- Phase 3 Complete ---")

if __name__ == "__main__":
    if len(sys.argv) != 2: 
        print("Usage: python 04_analyze_and_plot_results.py /path/to/config.yaml")
        sys.exit(1)
    with open(sys.argv[1], 'r') as f:
        config = yaml.safe_load(f)
    analyze_and_plot_tracks(config)
