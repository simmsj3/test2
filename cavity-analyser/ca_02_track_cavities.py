# 02_track_cavities.py
# Phase 2: Cavity Tracking.
# Aligns structures and tracks cavities across frames using a cost function
# based on centroid distance and volume similarity.

import os
import sys
import json
import yaml
import logging
import re
import numpy as np
from collections import defaultdict
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from common_utils import setup_logging, discover_files_and_frames, parse_pdb_for_resids_and_coords, cleanup_previous_outputs

def load_enriched_cavity_data(json_dir, config):
    """Loads all enriched JSON files and organizes them by frame number."""
    pdb_frame_map = discover_files_and_frames(
        directory=config['pdb_directory'],
        prefix=config['pdb_prefix'],
        suffix=config['pdb_suffix']
    )
    frame_to_pdb_map = {frame: os.path.basename(path) for frame, path in pdb_frame_map.items()}

    all_frames_data = {}
    json_files = sorted([f for f in os.listdir(json_dir) if f.endswith('_cavity_analysis.json')])
    
    pattern = re.compile(f"^{re.escape(config['pdb_prefix'])}(\d+){re.escape(config['pdb_suffix'].replace('.pdb', ''))}")

    for json_filename in json_files:
        match = pattern.search(json_filename)
        if not match: continue
        frame_num = int(match.group(1))
        
        try:
            with open(os.path.join(json_dir, json_filename), 'r') as f: data = json.load(f)
            cavities = [{'original_cavity_id': cavity_id, **props} for cavity_id, props in data.items()]
            all_frames_data[frame_num] = {'cavities': cavities, 'pdb_filename': frame_to_pdb_map.get(frame_num, "Unknown")}
        except (json.JSONDecodeError, KeyError) as e:
            logging.warning(f"Could not process or parse file {json_filename}: {e}")
            continue

    logging.info(f"Loaded cavity data for {len(all_frames_data)} frames.")
    return all_frames_data

def align_centroids(all_frames_data, config):
    """Aligns all centroids to a common reference PDB structure."""
    logging.info("--- Aligning all cavity centroids to the reference structure ---")
    ref_pdb_path = config['align_ref_pdb']
    if not os.path.exists(ref_pdb_path):
        logging.error(f"Reference PDB for alignment not found: {ref_pdb_path}. Aborting."); sys.exit(1)
    
    ref_resids, ref_coords = parse_pdb_for_resids_and_coords(ref_pdb_path)
    if ref_coords is None:
        logging.error(f"Could not parse reference PDB: {ref_pdb_path}. Aborting."); sys.exit(1)
    
    for frame in sorted(all_frames_data.keys()):
        mobile_pdb_path = os.path.join(config['pdb_directory'], all_frames_data[frame]['pdb_filename'])
        if not os.path.exists(mobile_pdb_path):
            logging.warning(f"PDB file not found for frame {frame}: {mobile_pdb_path}. Skipping alignment."); continue
            
        mobile_resids, mobile_coords = parse_pdb_for_resids_and_coords(mobile_pdb_path)
        if mobile_coords is None:
            logging.warning(f"Could not parse PDB for frame {frame}: {mobile_pdb_path}. Skipping alignment."); continue

        common_resids = np.intersect1d(ref_resids, mobile_resids)
        ref_indices = [np.where(ref_resids == r)[0][0] for r in common_resids]
        mobile_indices = [np.where(mobile_resids == r)[0][0] for r in common_resids]
        
        ref_subset, mobile_subset = ref_coords[ref_indices, :], mobile_coords[mobile_indices, :]
        mobile_centroid, ref_centroid = np.mean(mobile_subset, axis=0), np.mean(ref_subset, axis=0)
        mobile_centered, ref_centered = mobile_subset - mobile_centroid, ref_subset - ref_centroid
        cov_matrix = np.dot(mobile_centered.T, ref_centered)
        U, S, Vt = np.linalg.svd(cov_matrix)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0.0: S[-1] = -S[-1]; U[:, -1] = -U[:, -1]
        rotation_matrix = np.dot(U, Vt)
        
        for cavity in all_frames_data[frame]['cavities']:
            original_centroid = np.array(cavity['centroid'])
            transformed_centroid = np.dot(original_centroid - mobile_centroid, rotation_matrix) + ref_centroid
            cavity['aligned_centroid'] = [round(c, 3) for c in transformed_centroid.tolist()]
            
    logging.info("Alignment complete.")
    return all_frames_data

def track_cavities(config):
    run_dir = os.path.join(config['output_root_directory'], config['run_prefix'])
    log_dir = os.path.join(run_dir, "logs")
    enriched_json_dir = os.path.join(run_dir, "per_frame_json_enriched")
    
    setup_logging(os.path.join(log_dir, "02_cavity_tracking.log"))
    
    paths_to_clean = [
        os.path.join(run_dir, "tracked_cavities_analysis.json"),
        os.path.join(run_dir, "stitched_cavities_analysis.json"),
        os.path.join(run_dir, "stitching_report.txt"),
        os.path.join(run_dir, "plots"),
        os.path.join(run_dir, "cavity_tracks_filtered.pdb"),
        os.path.join(run_dir, "residue_cavity_involvement_filtered.json")
    ]
    cleanup_previous_outputs(paths_to_clean)

    logging.info("--- Phase 2: Tracking Cavities Across Trajectory ---")
    
    all_frames_data = load_enriched_cavity_data(enriched_json_dir, config)
    all_frames_data = align_centroids(all_frames_data, config)

    max_dist = config.get('tracking_max_distance', 3.0)
    volume_weight = config.get('volume_penalty_weight', 0.01)
    logging.info(f"Using a maximum centroid distance of {max_dist} Å for tracking.")
    logging.info(f"Using a volume penalty weight of {volume_weight} for matching.")
    
    sorted_frames = sorted(all_frames_data.keys())
    next_track_id, active_tracks, all_tracked_cavities = 0, {}, defaultdict(list)

    if sorted_frames:
        first_frame = sorted_frames[0]
        for cavity in all_frames_data[first_frame]['cavities']:
            track_id = f"cavity_track_{next_track_id}"
            cavity['track_id'] = track_id
            active_tracks[track_id] = cavity
            all_tracked_cavities[track_id].append({'frame': first_frame, **cavity})
            next_track_id += 1
        logging.info(f"Initialized {len(active_tracks)} tracks from frame {first_frame}.")

    for i in range(len(sorted_frames) - 1):
        prev_cavities = list(active_tracks.values())
        curr_cavities = all_frames_data[sorted_frames[i+1]]['cavities']
        
        if not prev_cavities or not curr_cavities:
            if not prev_cavities and curr_cavities:
                for cavity in curr_cavities:
                    track_id = f"cavity_track_{next_track_id}"
                    cavity['track_id'] = track_id; active_tracks[track_id] = cavity
                    all_tracked_cavities[track_id].append({'frame': sorted_frames[i+1], **cavity})
                    next_track_id += 1
            else: active_tracks.clear()
            continue
        
        prev_centroids = np.array([c['aligned_centroid'] for c in prev_cavities])
        curr_centroids = np.array([c['aligned_centroid'] for c in curr_cavities])
        prev_volumes = np.array([c['volume_A3'] for c in prev_cavities])
        curr_volumes = np.array([c['volume_A3'] for c in curr_cavities])

        dist_matrix = cdist(prev_centroids, curr_centroids)
        volume_diff_matrix = np.abs(prev_volumes[:, np.newaxis] - curr_volumes)
        cost_matrix = dist_matrix + (volume_weight * volume_diff_matrix)
        
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matched_curr_indices, new_active_tracks = set(), {}
        for r, c in zip(row_ind, col_ind):
            if dist_matrix[r, c] < max_dist:
                prev_track_id = prev_cavities[r]['track_id']
                matched_cavity = curr_cavities[c]
                matched_cavity['track_id'] = prev_track_id
                new_active_tracks[prev_track_id] = matched_cavity
                all_tracked_cavities[prev_track_id].append({'frame': sorted_frames[i+1], **matched_cavity})
                matched_curr_indices.add(c)
        active_tracks = new_active_tracks
        
        for c_idx, cavity in enumerate(curr_cavities):
            if c_idx not in matched_curr_indices:
                track_id = f"cavity_track_{next_track_id}"
                cavity['track_id'] = track_id; active_tracks[track_id] = cavity
                all_tracked_cavities[track_id].append({'frame': sorted_frames[i+1], **cavity})
                next_track_id += 1

    output_json_path = os.path.join(run_dir, "tracked_cavities_analysis.json")
    with open(output_json_path, 'w') as f: json.dump(all_tracked_cavities, f, indent=4)

    logging.info("--- Tracking Summary ---")
    lifespans = [len(track) for track in all_tracked_cavities.values()]
    logging.info(f"Total number of unique cavity tracks discovered: {len(all_tracked_cavities)}")
    if lifespans:
        logging.info(f"Longest track lifespan: {max(lifespans)} frames")
        logging.info(f"Average track lifespan: {np.mean(lifespans):.2f} frames")
    logging.info(f"Final tracked data written to: {output_json_path}")
    logging.info("--- Phase 2 Complete ---")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python 02_track_cavities.py /path/to/config.yaml")
        sys.exit(1)
    with open(sys.argv[1], 'r') as f:
        config = yaml.safe_load(f)
    track_cavities(config)

