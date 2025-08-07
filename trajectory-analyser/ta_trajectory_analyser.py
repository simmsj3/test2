# --- SCRIPT: ta_trajectory_analyser.py (Final Version with Detailed PCA) ---
import os
import sys
import glob
import json
import yaml
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

# --- Helper Functions (No changes here) ---

def parse_pdb_for_calpha(filename):
    coords, res_ids = [], []
    try:
        with open(filename, 'r') as pdb_file:
            for line in pdb_file:
                if line.startswith('ATOM') and line[12:16].strip() == 'CA':
                    res_ids.append(f"{line[17:20].strip()}{line[22:26].strip()}")
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    except Exception as e: return None, None
    return np.array(coords), res_ids

def align_structures(mobile, reference):
    mobile_mean, ref_mean = np.mean(mobile, axis=0), np.mean(reference, axis=0)
    mobile_c, ref_c = mobile - mobile_mean, reference - ref_mean
    cov_matrix = np.dot(mobile_c.T, ref_c)
    U, S, Vt = np.linalg.svd(cov_matrix)
    d = np.linalg.det(Vt.T) * np.linalg.det(U.T)
    if d < 0: Vt[-1, :] *= -1
    rotation_matrix = np.dot(U, Vt)
    return np.dot(mobile_c, rotation_matrix) + ref_mean

def calculate_per_residue_rmsf(coords_window):
    mean_coords = np.mean(coords_window, axis=0)
    return np.sqrt(np.mean(np.sum((coords_window - mean_coords)**2, axis=2), axis=0))

def cosine_similarity(v1, v2):
    dot, norm = np.dot(v1, v2), np.linalg.norm(v1) * np.linalg.norm(v2)
    return dot / norm if norm > 1e-9 else 0.0

# +++ UPGRADED HELPER FOR LOCAL PCA (returns top 3 PCs) +++
def run_local_pca(coords_window, res_ids, top_n, global_pcs):
    """
    Performs PCA on a window, describes the top 3 PCs, and compares them to global PCs.
    """
    n_frames, n_atoms, _ = coords_window.shape
    num_pcs_to_analyze = min(3, n_frames -1)
    if num_pcs_to_analyze < 1: return None

    reshaped_window = coords_window.reshape(n_frames, -1)
    fluctuations = reshaped_window - np.mean(reshaped_window, axis=0)
    
    local_pca = PCA(n_components=num_pcs_to_analyze)
    local_pca.fit(fluctuations)
    
    analysis_results = {
        "local_eigenvalues": local_pca.explained_variance_.tolist(),
        "local_explained_variance_ratios": local_pca.explained_variance_ratio_.tolist(),
        "motions": []
    }

    for i in range(num_pcs_to_analyze):
        local_pc_vector = local_pca.components_[i]
        pc_reshaped = local_pc_vector.reshape(n_atoms, 3)
        
        contribution_mags = np.linalg.norm(pc_reshaped, axis=1)
        top_indices = np.argsort(contribution_mags)[-top_n:][::-1]
        top_residues = [res_ids[j] for j in top_indices]
        
        motion_desc = {
            f"local_PC{i+1}_description": f"Dominant local motion involves: {', '.join(top_residues)}.",
            f"similarity_to_global_PC1": round(cosine_similarity(local_pc_vector, global_pcs[0]), 2),
            f"similarity_to_global_PC2": round(cosine_similarity(local_pc_vector, global_pcs[1]), 2),
            f"similarity_to_global_PC3": round(cosine_similarity(local_pc_vector, global_pcs[2]), 2)
        }
        analysis_results["motions"].append(motion_desc)
        
    return analysis_results

# --- Main Analysis Function ---

def run_trajectory_analysis(config):
    """Performs time-resolved RMSF, global PCA, and targeted local PCA on events."""
    print("--- Comprehensive Trajectory Analysis (Global & Local, Detailed PCA) ---")
    
    # --- Configuration and Path Setup ---
    run_dir = os.path.join(config['output_root_directory'], config['run_prefix'])
    pdb_dir = os.path.join(config['output_root_directory'], config['scwrl_output_dir_name'])
    output_dir = os.path.join(run_dir, config['trajectory_analysis_dir_name'])
    data_dir = os.path.join(output_dir, config.get('trajectory_analysis', {}).get('data_subdir_name', 'data'))
    summary_dir = os.path.join(output_dir, config.get('trajectory_analysis', {}).get('summary_subdir_name', 'summary'))
    os.makedirs(data_dir, exist_ok=True); os.makedirs(summary_dir, exist_ok=True)
    
    ta_config = config.get('trajectory_analysis', {})
    pdb_prefix = config.get('pdb_prefix', 'file'); pdb_suffix = config.get('pdb_suffix', '_cleaned_scwrl.pdb')
    output_prefix = ta_config.get('output_prefix', 'trajectory_analysis')
    window = ta_config.get('window', 10); step = ta_config.get('step', 2); z_score = ta_config.get('z_score', 2.0); top_n = ta_config.get('top_n', 10)
    
    # --- Data Loading and Global Alignment ---
    pdb_files = sorted([f for f in os.listdir(pdb_dir) if f.startswith(pdb_prefix) and f.endswith(pdb_suffix)])
    if not pdb_files: print(f"Error: No PDB files found in '{pdb_dir}'."); return
    
    print(f"Found {len(pdb_files)} PDB frames. Loading and aligning...")
    reference_coords, res_ids = parse_pdb_for_calpha(os.path.join(pdb_dir, pdb_files[0]))
    if res_ids is None: print("Error: Could not parse reference PDB."); return
    
    trajectory_coords = np.zeros((len(pdb_files), reference_coords.shape[0], 3))
    trajectory_coords[0] = reference_coords
    for i in range(1, len(pdb_files)):
        mobile_coords, _ = parse_pdb_for_calpha(os.path.join(pdb_dir, pdb_files[i]))
        if mobile_coords is not None and mobile_coords.shape == reference_coords.shape:
            trajectory_coords[i] = align_structures(mobile_coords, reference_coords)
        else:
            trajectory_coords[i] = reference_coords

    n_frames = trajectory_coords.shape[0]

    # --- Time-Resolved RMSF and Event Detection ---
    print("\n--- Running Time-Resolved RMSF Profiling ---")
    all_rmsf_profiles, window_centers = [], []
    for start in range(0, n_frames - window, step):
        all_rmsf_profiles.append(calculate_per_residue_rmsf(trajectory_coords[start : start + window]))
        window_centers.append(start + window // 2)
    all_rmsf_profiles = np.array(all_rmsf_profiles)
    similarities = [cosine_similarity(all_rmsf_profiles[i], all_rmsf_profiles[i+1]) for i in range(len(all_rmsf_profiles) - 1)]
    transition_threshold = np.mean(similarities) - z_score * np.std(similarities)
    transition_indices = [i for i, s in enumerate(similarities) if s < transition_threshold]
    print(f"Found {len(transition_indices)} potential mobility transition events.")

    # --- Global PCA ---
    print("\n--- Running Global PCA ---")
    reshaped_traj = trajectory_coords.reshape(n_frames, -1)
    fluctuations = reshaped_traj - np.mean(reshaped_traj, axis=0)
    global_pca = PCA(n_components=10)
    global_projections = global_pca.fit_transform(fluctuations)
    
    # --- Build LLM Report with Targeted Local PCA ---
    llm_report = {"trajectory_summary": {}}
    events_of_interest = []
    print("\n--- Analyzing Event-Centric Local Dynamics ---")
    for i in transition_indices:
        transition_frame = window_centers[i]
        pre_start, pre_end = max(0, transition_frame - window), transition_frame
        post_start, post_end = transition_frame, min(n_frames, transition_frame + window)

        pre_pca_results = run_local_pca(trajectory_coords[pre_start:pre_end], res_ids, top_n, global_pca.components_)
        post_pca_results = run_local_pca(trajectory_coords[post_start:post_end], res_ids, top_n, global_pca.components_)

        events_of_interest.append({
            "transition_frame_boundary": transition_frame,
            "similarity_score": round(similarities[i], 4),
            "pre_transition_local_pca": pre_pca_results,
            "post_transition_local_pca": post_pca_results
        })
        
    llm_report["trajectory_summary"]["mobility_transition_events"] = events_of_interest
    
    # Create the global PCA summary
    global_pca_summary = {
        "global_eigenvalues": global_pca.explained_variance_.tolist(),
        "top_10_explained_variance_ratio": global_pca.explained_variance_ratio_.tolist(),
        "projections_on_pcs": {f"PC{i+1}": global_projections[:, i].tolist() for i in range(10)},
        "top_pc_descriptions": []
    }
    for i in range(3): # Describe top 3
        pc_vector = global_pca.components_[i].reshape(-1, 3)
        contribution_mags = np.linalg.norm(pc_vector, axis=1)
        top_indices = np.argsort(contribution_mags)[-top_n:][::-1]
        top_residues = [res_ids[j] for j in top_indices]
        global_pca_summary["top_pc_descriptions"].append({
            f"PC{i+1}_description": f"Dominant motion involves: {', '.join(top_residues)}."
        })
    llm_report["trajectory_summary"]["global_pca"] = global_pca_summary

    # --- Save Final Reports ---
    json_report_path = os.path.join(summary_dir, f"{output_prefix}_summary.json")
    with open(json_report_path, 'w') as f: json.dump(llm_report, f, indent=4)
    print(f"\n[OUTPUT] Trajectory summary saved to: {json_report_path}")

if __name__ == "__main__":
    if len(sys.argv) != 2: print("Usage: python ta_trajectory_analyser.py /path/to/config.yaml"); sys.exit(1)
    with open(sys.argv[1], 'r') as f: config = yaml.safe_load(f)
    run_trajectory_analysis(config)
