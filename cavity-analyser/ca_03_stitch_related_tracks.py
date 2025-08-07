# 04_stitch_related_tracks.py
# Phase 4: Track Stitching.
# Reads the output of Phase 2 and merges tracks that are genealogically
# related based on residue similarity and temporal proximity.

import os
import sys
import json
import yaml
import logging
from collections import defaultdict
from common_utils import setup_logging, jaccard_similarity

def find_parent(parent_map, track_id):
    """Finds the ultimate root parent of a track in a disjoint set."""
    if parent_map[track_id] == track_id:
        return track_id
    parent_map[track_id] = find_parent(parent_map, parent_map[track_id])
    return parent_map[track_id]

def union_sets(parent_map, track_info, id1, id2):
    """Merges two sets, ensuring the one that starts earlier becomes the parent."""
    parent1 = find_parent(parent_map, id1)
    parent2 = find_parent(parent_map, id2)
    if parent1 != parent2:
        if track_info[parent1]['start_frame'] <= track_info[parent2]['start_frame']:
            parent_map[parent2] = parent1
        else:
            parent_map[parent1] = parent2

def stitch_tracks(config):
    run_dir = os.path.join(config['output_root_directory'], config['run_prefix'])
    log_dir = os.path.join(run_dir, "logs")
    input_json = os.path.join(run_dir, "tracked_cavities_analysis.json")
    output_json = os.path.join(run_dir, "stitched_cavities_analysis.json")
    report_path = os.path.join(run_dir, "stitching_report.txt")
    
    setup_logging(os.path.join(log_dir, "04_track_stitching.log"))
    
    logging.info("--- Phase 4: Stitching Genealogically Related Tracks ---")

    if not os.path.exists(input_json):
        logging.error(f"Input file not found: {input_json}. Please run phase 2 first."); sys.exit(1)
    
    with open(input_json, 'r') as f: all_tracks = json.load(f)
    
    jaccard_thresh = config.get('stitching_jaccard_threshold', 0.4)
    frame_gap_thresh = config.get('stitching_max_frame_gap', 5)
    logging.info(f"Loaded {len(all_tracks)} tracks. Using Jaccard threshold >= {jaccard_thresh} and max frame gap <= {frame_gap_thresh}.")

    track_info = {}
    for track_id, track_data in all_tracks.items():
        if not track_data: continue
        all_residues = set().union(*(d['contacting_residues'] for d in track_data))
        frames = [d['frame'] for d in track_data]
        track_info[track_id] = {
            'residues': all_residues,
            'start_frame': min(frames),
            'end_frame': max(frames),
        }
        
    parent_map = {track_id: track_id for track_id in track_info}
    stitching_report = []

    sorted_tracks = sorted(track_info.keys(), key=lambda tid: track_info[tid]['start_frame'])

    for i in range(len(sorted_tracks)):
        for j in range(i + 1, len(sorted_tracks)):
            id1, id2 = sorted_tracks[i], sorted_tracks[j]
            info1, info2 = track_info[id1], track_info[id2]
            
            if info2['start_frame'] > info1['end_frame'] and (info2['start_frame'] - info1['end_frame']) <= frame_gap_thresh:
                similarity = jaccard_similarity(info1['residues'], info2['residues'])
                if similarity >= jaccard_thresh:
                    union_sets(parent_map, track_info, id1, id2)
                    stitching_report.append(
                        f"Found link: {id1} (ends {info1['end_frame']}) -> {id2} (starts {info2['start_frame']}) | "
                        f"Jaccard Similarity: {similarity:.3f}"
                    )

    stitched_groups = defaultdict(list)
    for track_id in track_info:
        root = find_parent(parent_map, track_id)
        stitched_groups[root].extend(all_tracks[track_id])

    final_stitched_tracks = {
        f"stitched_{i}": sorted(data, key=lambda d: d['frame'])
        for i, data in enumerate(stitched_groups.values())
    }

    with open(output_json, 'w') as f:
        json.dump(final_stitched_tracks, f, indent=4)
    logging.info(f"Successfully wrote {len(final_stitched_tracks)} final tracks to {output_json}")

    with open(report_path, 'w') as f:
        if stitching_report:
            f.write("--- Stitching Report ---\n")
            f.writelines(line + "\n" for line in stitching_report)
        else:
            f.write("No tracks were stitched together based on the current criteria.\n")
    logging.info(f"Stitching report saved to {report_path}")
    logging.info("--- Phase 4 Complete ---")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python 03_stitch_related_tracks.py /path/to/config.yaml")
        sys.exit(1)
    with open(sys.argv[1], 'r') as f:
        config = yaml.safe_load(f)
    stitch_tracks(config)
