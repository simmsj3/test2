# 01a_enrich_json_with_centroids.py
# Phase 1.5: Data Enrichment.
# Reads the raw JSONs from Phase 1, calculates centroids and radius of gyration,
# and writes new, "enriched" JSON files for the tracking step.

import os
import sys
import json
import yaml
import logging
import numpy as np
from common_utils import setup_logging, discover_files_and_frames, calculate_radius_of_gyration, cleanup_previous_outputs

def parse_ligand_pdb_for_coords(pdb_file):
    """Parses atom coordinates from a PDB or PDBQT file."""
    coords = []
    try:
        with open(pdb_file, 'r') as f:
            for line in f:
                if line.startswith(('ATOM', 'HETATM')):
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    except (IOError, ValueError) as e:
        logging.error(f"Could not read or parse ligand file {pdb_file}: {e}")
        return None
    return np.array(coords) if coords else None

def enrich_cavity_data(config):
    run_dir = os.path.join(config['output_root_directory'], config['run_prefix'])
    log_dir = os.path.join(run_dir, "logs")
    original_json_dir = os.path.join(run_dir, "per_frame_json")
    enriched_json_dir = os.path.join(run_dir, "per_frame_json_enriched")
    autosite_work_dir = os.path.join(run_dir, "autosite_work")
    
    setup_logging(os.path.join(log_dir, "01a_enrich_json.log"))

    cleanup_previous_outputs([enriched_json_dir])
    
    os.makedirs(enriched_json_dir, exist_ok=True)

    logging.info("--- Phase 1.5: Enriching JSON data with Cavity Centroids and Rg ---")
    logging.info(f"Reading original JSONs from: {original_json_dir}")
    logging.info(f"Writing enriched JSONs to: {enriched_json_dir}")

    json_files = sorted([f for f in os.listdir(original_json_dir) if f.endswith('_cavity_analysis.json')])
    if not json_files:
        logging.error(f"No '_cavity_analysis.json' files found in {original_json_dir}. Aborting."); sys.exit(1)

    logging.info(f"Found {len(json_files)} JSON files to process.")
    
    processed_count = 0
    for json_filename in json_files:
        original_json_path = os.path.join(original_json_dir, json_filename)
        base_name = json_filename.replace('_cavity_analysis.json', '')
        frame_work_dir = os.path.join(autosite_work_dir, base_name)

        if not os.path.isdir(frame_work_dir):
            logging.warning(f"Could not find corresponding work directory: {frame_work_dir}. Skipping."); continue

        try:
            with open(original_json_path, 'r') as f: cavity_data = json.load(f)
        except json.JSONDecodeError:
            logging.error(f"Could not parse JSON file: {json_filename}. Skipping."); continue
            
        enriched_cavity_data = {}
        for cavity_id, cavity_info in cavity_data.items():
            pseudoligand_pdb_path = os.path.join(frame_work_dir, cavity_id)
            if not os.path.exists(pseudoligand_pdb_path):
                logging.warning(f"Pseudoligand file not found: {pseudoligand_pdb_path}. Skipping this cavity."); continue

            coords = parse_ligand_pdb_for_coords(pseudoligand_pdb_path)
            if coords is None or len(coords) == 0:
                logging.warning(f"No coordinates found in {pseudoligand_pdb_path}. Skipping."); continue
            
            centroid = np.mean(coords, axis=0)
            radius_gyration = calculate_radius_of_gyration(coords)

            new_cavity_info = cavity_info.copy()
            new_cavity_info['centroid'] = [round(c, 3) for c in centroid.tolist()]
            new_cavity_info['radius_of_gyration_A'] = round(radius_gyration, 3)
            enriched_cavity_data[cavity_id] = new_cavity_info

        enriched_json_path = os.path.join(enriched_json_dir, json_filename)
        with open(enriched_json_path, 'w') as f: json.dump(enriched_cavity_data, f, indent=4)
        processed_count += 1

    logging.info(f"--- Enrichment Summary ---")
    logging.info(f"Successfully processed and enriched {processed_count} out of {len(json_files)} JSON files.")
    logging.info("--- Phase 1.5 Complete ---")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python 01a_enrich_json_with_centroids.py /path/to/config.yaml")
        sys.exit(1)
    with open(sys.argv[1], 'r') as f:
        config = yaml.safe_load(f)
    enrich_cavity_data(config)
