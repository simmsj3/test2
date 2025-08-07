import os
import json
import numpy as np
import logging
import sys
import yaml
import glob
import argparse
from collections import defaultdict
from multiprocessing import Pool, cpu_count

# --- Constants and Definitions ---
AA_3_TO_1 = {
    'CYS': 'C', 'ASP': 'D', 'SER': 'S', 'GLN': 'Q', 'LYS': 'K',
    'ILE': 'I', 'PRO': 'P', 'THR': 'T', 'PHE': 'F', 'ASN': 'N',
    'GLY': 'G', 'HIS': 'H', 'LEU': 'L', 'ARG': 'R', 'TRP': 'W',
    'ALA': 'A', 'VAL': 'V', 'GLU': 'E', 'TYR': 'Y', 'MET': 'M'
}
BACKBONE_ATOMS = {'N', 'CA', 'C', 'O'}
AA_CLASSES = {
    "positive": ["LYS", "ARG", "HIS"], "negative": ["ASP", "GLU"],
    "aromatic": ["PHE", "TYR", "TRP", "HIS"],
    "polar": ["ASN", "GLN", "SER", "THR", "CYS", "TYR", "TRP"],
    "hydrophobic": ["ALA", "VAL", "LEU", "ILE", "MET", "PRO", "PHE", "TRP"]
}

# --- Core Functions ---

def get_sidechain_centroids_from_pdb(pdb_content):
    """Parses PDB content to calculate side-chain centroids and get backbone coordinates."""
    residue_atoms = defaultdict(lambda: {'res_name': '', 'atoms': {}})
    backbone_coords = defaultdict(dict)

    for line in pdb_content.splitlines():
        if not line.startswith('ATOM'):
            continue
        
        alt_loc = line[16:17].strip()
        if alt_loc not in ('', 'A'):
            continue
        
        try:
            res_name = line[17:20].strip()
            res_id = int(line[22:26])
            chain_id = line[21]
            atom_name = line[12:16].strip()
            coord = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            
            res_key = (chain_id, res_id)
            residue_atoms[res_key]['res_name'] = res_name
            residue_atoms[res_key]['atoms'][atom_name] = coord
            if atom_name in BACKBONE_ATOMS:
                backbone_coords[res_key][atom_name] = coord
        except (ValueError, IndexError):
            continue

    final_centroids, final_res_ids, final_res_keys = [], [], []
    for res_key in sorted(residue_atoms.keys()):
        res_data = residue_atoms[res_key]
        res_name_3 = res_data['res_name']
        
        if res_name_3 == 'GLY':
            centroid = res_data['atoms'].get('CA')
        else:
            sidechain_coords = [c for name, c in res_data['atoms'].items() if name not in BACKBONE_ATOMS]
            centroid = np.mean(sidechain_coords, axis=0) if sidechain_coords else res_data['atoms'].get('CA')

        if centroid is not None:
            final_centroids.append(centroid)
            one_letter_code = AA_3_TO_1.get(res_name_3, 'X')
            final_res_ids.append(f"{one_letter_code}{res_key[1]}")
            final_res_keys.append(res_key)
            
    return np.array(final_centroids), final_res_ids, final_res_keys, backbone_coords

def is_line_of_sight_clear(p1, p2, res_key1, res_key2, backbone_coords, occlusion_radius):
    """Checks if the line of sight between two points is obstructed by backbone atoms."""
    direction = p2 - p1
    length_sq = np.dot(direction, direction)
    if length_sq == 0: return True
    
    direction_norm = direction / np.sqrt(length_sq)
    occlusion_radius_sq = occlusion_radius**2

    for res_key, atoms in backbone_coords.items():
        if res_key == res_key1 or res_key == res_key2:
            continue
        for atom_coord in atoms.values():
            v = atom_coord - p1
            t = np.dot(v, direction_norm)
            if 0 < t < np.sqrt(length_sq):
                projection = p1 + t * direction_norm
                if np.sum((atom_coord - projection)**2) < occlusion_radius_sq:
                    return False
    return True

def classify_interaction(res1_name, res2_name, dist, cutoffs):
    """Classifies the interaction type based on amino acid properties and distance."""
    res1_3_letter = next((k for k, v in AA_3_TO_1.items() if v == res1_name[0]), None)
    res2_3_letter = next((k for k, v in AA_3_TO_1.items() if v == res2_name[0]), None)
    if not res1_3_letter or not res2_3_letter: return None, None

    is_sb = (res1_3_letter in AA_CLASSES["positive"] and res2_3_letter in AA_CLASSES["negative"]) or \
            (res1_3_letter in AA_CLASSES["negative"] and res2_3_letter in AA_CLASSES["positive"])
    is_pi = res1_3_letter in AA_CLASSES["aromatic"] and res2_3_letter in AA_CLASSES["aromatic"]
    is_polar1 = res1_3_letter in AA_CLASSES["polar"] or res1_3_letter in AA_CLASSES["positive"] or res1_3_letter in AA_CLASSES["negative"]
    is_polar2 = res2_3_letter in AA_CLASSES["polar"] or res2_3_letter in AA_CLASSES["positive"] or res2_3_letter in AA_CLASSES["negative"]
    is_hb = is_polar1 and is_polar2 and not is_sb
    is_f = res1_3_letter in AA_CLASSES["hydrophobic"] and res2_3_letter in AA_CLASSES["hydrophobic"]

    for type_key, name, cond in [("salt_bridge", "Salt Bridge", is_sb), ("pi_stacking", "Pi-Pi Stacking", is_pi),
                                 ("hydrogen_bond", "Hydrogen Bond", is_hb), ("hydrophobic", "Hydrophobic", is_f),
                                 ("vdw", "Van der Waals", True)]:
        if cond:
            if dist < cutoffs[type_key]["strong"]: return name, "strong"
            if dist < cutoffs[type_key]["weak"]: return name, "weak"
    return None, None

def _process_single_pdb_for_contact_map(args_tuple):
    pdb_file_path, config_for_worker = args_tuple
    pdb_filename = os.path.basename(pdb_file_path)
    base_name = os.path.splitext(pdb_filename)[0]
    output_dir = config_for_worker['output_directory']
    distance_cutoff = config_for_worker.get('contact_distance_cutoff', 8.0)
    line_of_sight_filter = config_for_worker.get('line_of_sight_filter', True)
    occlusion_radius = config_for_worker.get('occlusion_radius', 2.0)
    interaction_cutoffs = config_for_worker.get('cutoffs')

    output_json_path = os.path.join(output_dir, f"{base_name}_contact_map.json")

    try:
        logging.info(f"Processing {pdb_filename}...")
        with open(pdb_file_path, 'r') as f:
            pdb_content = f.read()

        centroids, res_ids, res_keys, backbone_data = get_sidechain_centroids_from_pdb(pdb_content)
        if centroids is None or len(centroids) == 0:
            logging.warning(f"  - No coordinates extracted from {pdb_filename}. Skipping.")
            return f"SKIPPED: No coordinates for {pdb_filename}"

        num_residues = len(centroids)
        contacts = []
        for i in range(num_residues):
            for j in range(i + 1, num_residues):
                # Skip adjacent residues
                if abs(res_keys[i][1] - res_keys[j][1]) <= 1 and res_keys[i][0] == res_keys[j][0]:
                    continue

                distance = np.linalg.norm(centroids[i] - centroids[j])
                if distance > distance_cutoff:
                    continue

                los_clear = True
                if line_of_sight_filter:
                    los_clear = is_line_of_sight_clear(centroids[i], centroids[j], res_keys[i], res_keys[j], backbone_data, occlusion_radius)
                
                int_type, strength = classify_interaction(res_ids[i], res_ids[j], distance, interaction_cutoffs)
                
                if int_type:
                    contacts.append({
                        'residue1': res_ids[i],
                        'residue2': res_ids[j],
                        'distance': round(distance, 3),
                        'interaction_type': int_type,
                        'strength': strength,
                        'line_of_sight_clear': los_clear
                    })

        with open(output_json_path, 'w') as f:
            json.dump(contacts, f, indent=4)
        logging.info(f"  - Saved enhanced contact map to {output_json_path}")
        return f"SUCCESS: {pdb_filename}"

    except Exception as e:
        logging.error(f"An unexpected error occurred for {pdb_filename}: {e}")
        return f"FAILED: {e}"

def run_contact_map_analysis(config):
    """Main function to run contact map analysis across a trajectory."""
    pdb_directory = config['pdb_directory']
    pdb_prefix = config['pdb_prefix']
    pdb_suffix = config['pdb_suffix']
    output_dir = config['output_directory']
    num_jobs = config.get('parallel_jobs', cpu_count())

    logging.info("--- Starting Enhanced Contact Map Analysis ---")
    logging.info(f"Input PDB directory: {pdb_directory}")
    logging.info(f"Output directory: {output_dir}")
    logging.info(f"Max contact distance: {config.get('contact_distance_cutoff', 8.0)} Å")
    logging.info(f"Line-of-sight filter enabled: {config.get('line_of_sight_filter', True)}")

    pdb_files = sorted(glob.glob(os.path.join(pdb_directory, f"{pdb_prefix}*{pdb_suffix}")))
    if not pdb_files:
        logging.warning(f"No PDB files found matching pattern. Skipping analysis.")
        return

    tasks = []
    for pdb_file_path in pdb_files:
        # Pass only the necessary config parameters to the worker function
        worker_config = {
            'output_directory': output_dir,
            'contact_distance_cutoff': config.get('contact_distance_cutoff', 8.0),
            'line_of_sight_filter': config.get('line_of_sight_filter', True),
            'occlusion_radius': config.get('occlusion_radius', 2.0),
            'cutoffs': config.get('cutoffs')
        }
        tasks.append((pdb_file_path, worker_config))

    logging.info(f"Starting contact map analysis with {num_jobs} parallel jobs...")
    with Pool(processes=num_jobs) as pool:
        results = pool.map(_process_single_pdb_for_contact_map, tasks)

    success_count = sum(1 for r in results if "SUCCESS" in r)
    skipped_count = sum(1 for r in results if "SKIPPED" in r)
    logging.info(f"--- Contact Map Analysis Summary ---")
    logging.info(f"Successfully processed {success_count} out of {len(tasks)} files.")
    logging.info(f"Skipped {skipped_count} files.")
    for res in results:
        if "FAILED" in res:
            logging.warning(res)
    logging.info("--- Enhanced Contact Map Analysis Complete ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Performs enhanced contact map analysis on PDB files.")
    parser.add_argument("--config", required=True, help="Path to the main YAML configuration file.")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        full_config = yaml.safe_load(f)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    cm_config = full_config.get('contact_map_analysis', {})
    cm_config['pdb_directory'] = full_config['scwrl_output_dir_name']
    cm_config['pdb_prefix'] = full_config['pdb_prefix']
    cm_config['pdb_suffix'] = '_cleaned_scwrl.pdb'
    cm_config['output_directory'] = os.path.join(full_config['output_root_directory'], full_config['run_prefix'], full_config['contact_map_analysis_dir_name'])
    
    os.makedirs(cm_config['output_directory'], exist_ok=True)
    
    run_contact_map_analysis(cm_config)
