# data_driven_event_detector.py

import os
import glob
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import sys
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# --- (PDB Parsing and Helper functions - same as before) ---
def parse_pdb_for_resids_and_coords(pdb_file):
    ca_coords, ca_resids = [], []
    try:
        with open(pdb_file, 'r') as f:
            for line in f:
                if line.startswith('ATOM') and line[12:16].strip() == 'CA':
                    ca_coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                    ca_resids.append(int(line[22:26]))
    except Exception as e:
        print(f"Error parsing {pdb_file}: {e}")
        return None, None
    return np.array(ca_resids), np.array(ca_coords)

def calculate_per_residue_rmsf(coords):
    mean_coords = np.mean(coords, axis=0)
    squared_dev = np.sum((coords - mean_coords)**2, axis=2)
    rmsf_vector = np.sqrt(np.mean(squared_dev, axis=0))
    return rmsf_vector

def cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)
    norm_v1, norm_v2 = np.linalg.norm(v1), np.linalg.norm(v2)
    return dot_product / (norm_v1 * norm_v2) if norm_v1 > 0 and norm_v2 > 0 else 0.0

def parse_residue_ranges(range_str):
    if not range_str: return []
    res_ids = set()
    for part in range_str.split(','):
        if '-' in part:
            start, end = map(int, part.split('-'))
            res_ids.update(range(start, end + 1))
        else:
            res_ids.add(int(part))
    return sorted(list(res_ids))

def format_residue_list_to_ranges(residue_list):
    if not residue_list: return ""
    residue_list = sorted(list(set(residue_list)))
    ranges = []
    if not residue_list: return ""

    start = residue_list[0]
    end = residue_list[0]

    for i in range(1, len(residue_list)):
        if residue_list[i] == end + 1:
            end = residue_list[i]
        else:
            if start == end:
                ranges.append(str(start))
            else:
                ranges.append(f"{start}-{end}")
            start = residue_list[i]
            end = residue_list[i]

    if start == end:
        ranges.append(str(start))
    else:
        ranges.append(f"{start}-{end}")
    
    return ",".join(ranges)

def run_trajectory_analysis(config):
    # Extract parameters from config
    pdb_directory = config['pdb_directory']
    pdb_prefix = config['pdb_prefix']
    output_prefix = config['output_file'] # This is now the base name for files, not a directory
    plots_output_dir = config['plots_output_dir']
    data_output_dir = config['data_output_dir']
    summary_output_dir = config['summary_output_dir']

    window = config.get('window', 10)
    step = config.get('step', 2)
    z_score = config.get('z_score', 2.0)
    top_n = config.get('top_n', 10)
    regionA = config.get('regionA', None)
    regionB = config.get('regionB', None)
    suggest_regions = config.get('suggest_regions', False)
    run_pca = config.get('run_pca', False)

    # --- Data Loading ---
    pdb_files = sorted(glob.glob(os.path.join(pdb_directory, f"{pdb_prefix}*pdb")))
    pattern_to_match = os.path.join(pdb_directory, f"{pdb_prefix}*pdb")
    if not pdb_files:
        raise FileNotFoundError(f"No PDB files found matching '{pattern_to_match}'")

    print(f"Found {len(pdb_files)} PDB files. Loading trajectory...")
    trajectory_coords, residue_ids = [], None
    for f in pdb_files:
        resids, coords = parse_pdb_for_resids_and_coords(f)
        if coords is not None:
            trajectory_coords.append(coords)
            if residue_ids is None: residue_ids = resids
    trajectory_coords = np.stack(trajectory_coords, axis=0)
    n_frames = trajectory_coords.shape[0]

    # --- Dynamic Mobility Profiling ---
    print("\n--- Running Dynamic Mobility Profiling ---")
    all_rmsf_profiles, window_centers = [], []
    time_resolved_pca_results = [] # Initialize list to store PCA results per window
    all_top_mobile_residues = [] # Initialize list to store top mobile residues per window
    for start_frame in range(0, n_frames - window, step):
        end_frame = start_frame + window
        rmsf_profile = calculate_per_residue_rmsf(trajectory_coords[start_frame:end_frame])
        all_rmsf_profiles.append(rmsf_profile)
        window_centers.append(start_frame + window // 2)

        # --- Time-Resolved PCA (if enabled) ---
        if run_pca:
            window_coords = trajectory_coords[start_frame:end_frame]
            
            # Centroid subtraction for alignment within the window
            # Reshape for PCA: (n_samples, n_features) where n_samples is frames in window, n_features is 3*n_residues
            n_frames_in_window, n_residues, _ = window_coords.shape
            
            # Center each frame's coordinates
            centered_coords = window_coords - np.mean(window_coords, axis=1, keepdims=True)
            
            # Reshape for PCA: (n_frames_in_window, n_residues * 3)
            pca_input_data = centered_coords.reshape(n_frames_in_window, n_residues * 3)
            
            pca = PCA(n_components=min(n_frames_in_window, n_residues * 3))
            pca.fit(pca_input_data)
            
            # Store explained variance ratio for the first few components
            # We'll store up to 5 components, or fewer if not available
            explained_variance_ratio = pca.explained_variance_ratio_[:min(5, pca.n_components_)]
            # Pad to a fixed length (e.g., 5) to ensure a proper 2D numpy array later
            padded_ratio = np.pad(explained_variance_ratio, (0, 5 - len(explained_variance_ratio)), 'constant').tolist()
            time_resolved_pca_results.append(padded_ratio)

        # Store top_n most mobile residues for the current window
        top_mobile_res_current_window = [int(residue_ids[j]) for j in np.argsort(rmsf_profile)[-top_n:][::-1]]
        all_top_mobile_residues.append(top_mobile_res_current_window)

    all_rmsf_profiles = np.array(all_rmsf_profiles)

    # Initialize time_resolved_pca_results outside the loop if not already done
    if run_pca and not time_resolved_pca_results: # Check if it's empty, meaning loop didn't run
        print("  - Warning: Time-resolved PCA was enabled but no windows were processed. Check window/step size and trajectory length.")
    
    # Convert to numpy array for easier handling
    if run_pca:
        time_resolved_pca_results = np.array(time_resolved_pca_results)

    # --- Mobility State Clustering ---
    print("\n--- Running Mobility State Clustering ---")
    if len(all_rmsf_profiles) > 1:
        range_n_clusters = range(2, min(10, len(all_rmsf_profiles)))
        if len(range_n_clusters) == 0:
            optimal_n_clusters = 1
            mobility_state_labels = np.zeros(len(all_rmsf_profiles), dtype=int)
            print("  - Not enough data points for clustering. Defaulting to 1 cluster.")
        else:
            silhouette_avg = []
            for num_clusters in range_n_clusters:
                kmeans = KMeans(n_clusters=num_clusters, random_state=0, n_init=10)
                cluster_labels = kmeans.fit_predict(all_rmsf_profiles)
                silhouette_avg.append(silhouette_score(all_rmsf_profiles, cluster_labels))
            
            optimal_n_clusters = range_n_clusters[np.argmax(silhouette_avg)]
            kmeans = KMeans(n_clusters=optimal_n_clusters, random_state=0, n_init=10)
            mobility_state_labels = kmeans.fit_predict(all_rmsf_profiles)
            print(f"  - Optimal number of clusters determined: {optimal_n_clusters} (based on Silhouette Score)")
    else:
        optimal_n_clusters = 1
        mobility_state_labels = np.zeros(len(all_rmsf_profiles), dtype=int)
        print("  - Not enough data points for clustering. Defaulting to 1 cluster.")
    
    similarities = []
    for i in range(len(all_rmsf_profiles) - 1):
        similarities.append(cosine_similarity(all_rmsf_profiles[i], all_rmsf_profiles[i+1]))

    pca_similarities = []
    if run_pca and len(time_resolved_pca_results) > 1:
        for i in range(len(time_resolved_pca_results) - 1):
            # Ensure both vectors have the same length for cosine similarity
            # Pad the shorter vector with zeros if necessary
            vec1 = np.array(time_resolved_pca_results[i])
            vec2 = np.array(time_resolved_pca_results[i+1])
            
            max_len = max(len(vec1), len(vec2))
            padded_vec1 = np.pad(vec1, (0, max_len - len(vec1)), 'constant')
            padded_vec2 = np.pad(vec2, (0, max_len - len(vec2)), 'constant')
            
            pca_similarities.append(cosine_similarity(padded_vec1, padded_vec2))

    # --- Multi-Phase Transition Agent ---

    # --- Cross-Correlation Analysis ---
    cross_correlation_results = {}
    if regionA and regionB:
        print("\n--- Running Cross-Correlation Analysis ---")
        regionA_resids = parse_residue_ranges(regionA)
        regionB_resids = parse_residue_ranges(regionB)

        # Map residue IDs to their indices in all_rmsf_profiles
        residue_id_to_idx = {res_id: idx for idx, res_id in enumerate(residue_ids)}

        regionA_indices = [residue_id_to_idx[res_id] for res_id in regionA_resids if res_id in residue_id_to_idx]
        regionB_indices = [residue_id_to_idx[res_id] for res_id in regionB_resids if res_id in residue_id_to_idx]

        if regionA_indices and regionB_indices:
            # Calculate average RMSF for each region across all windows
            regionA_rmsf_series = np.mean(all_rmsf_profiles[:, regionA_indices], axis=1)
            regionB_rmsf_series = np.mean(all_rmsf_profiles[:, regionB_indices], axis=1)

            # Compute cross-correlation
            correlation = np.correlate(regionA_rmsf_series - np.mean(regionA_rmsf_series), 
                                       regionB_rmsf_series - np.mean(regionB_rmsf_series), 
                                       mode='full')
            
            # Lags correspond to the indices of the correlation array
            lags = np.arange(-len(regionB_rmsf_series) + 1, len(regionA_rmsf_series))
            
            # Find the lag with the maximum correlation
            max_corr_idx = np.argmax(correlation)
            max_lag = lags[max_corr_idx]
            max_corr_value = correlation[max_corr_idx]

            cross_correlation_results = {
                "regionA_residues": regionA_resids,
                "regionB_residues": regionB_resids,
                "max_correlation_lag_in_windows": int(max_lag),
                "max_correlation_value": round(float(max_corr_value), 4),
                "interpretation": f"A positive lag ({max_lag}) means Region A's mobility leads Region B's mobility by {abs(max_lag) * step} frames. A negative lag means Region B leads Region A." if max_lag != 0 else "No significant lead/lag detected."
            }
            print(f"  - Max correlation at lag: {max_lag} windows (approx. {max_lag * step} frames)")
            print(f"  - Max correlation value: {round(float(max_corr_value), 4)}")
        else:
            print("  - Warning: One or both specified regions contain no valid residues found in the PDB files.")

    # --- Multi-Phase Transition Agent ---
    mean_similarity = np.mean(similarities)
    std_dev_similarity = np.std(similarities)
    transition_threshold = mean_similarity - z_score * std_dev_similarity

    llm_report = {
        "analysis_parameters": {
            "command_line": " ".join(sys.argv),
            "parsed_arguments": {
                'dir': pdb_directory,
                'pattern': f"{pdb_prefix}*pdb",
                'window': window,
                'step': step,
                'z_score': z_score,
                'top_n': top_n,
                'regionA': regionA,
                'regionB': regionB,
                'output_prefix': output_prefix,
                'suggest_regions': suggest_regions,
                'run_pca': run_pca
            },
            "calculated_transition_threshold": round(transition_threshold, 4)
        },
        "mobility_states_analysis": {
            "n_clusters": optimal_n_clusters,
            "state_sequence": mobility_state_labels.tolist(),
            "state_transitions": []
        },
        "cross_correlation_analysis": cross_correlation_results,
        "events_of_interest": []
    }

    if run_pca:
        llm_report["time_resolved_pca_analysis"] = {
            "window_centers": window_centers,
            "explained_variance_ratios": time_resolved_pca_results.tolist()
        }
        if len(pca_similarities) > 0:
            mean_pca_similarity = np.mean(pca_similarities)
            std_dev_pca_similarity = np.std(pca_similarities)
            pca_transition_threshold = mean_pca_similarity - z_score * std_dev_pca_similarity
            llm_report["time_resolved_pca_analysis"]["calculated_pca_transition_threshold"] = round(pca_transition_threshold, 4)
            llm_report["time_resolved_pca_analysis"]["pca_events_of_interest"] = []
            pca_transition_indices = [i for i, s in enumerate(pca_similarities) if s < pca_transition_threshold]
            print(f"\n--- PCA-based Transition Agent found {len(pca_transition_indices)} potential events ---")
            for i in pca_transition_indices:
                pca_transition_frame = window_centers[i]
                event_data = {
                    "transition_frame_boundary": pca_transition_frame,
                    "similarity_score": round(pca_similarities[i], 4),
                    "pre_transition_explained_variance": llm_report["time_resolved_pca_analysis"]["explained_variance_ratios"][i],
                    "post_transition_explained_variance": llm_report["time_resolved_pca_analysis"]["explained_variance_ratios"][i+1]
                }
                llm_report["time_resolved_pca_analysis"]["pca_events_of_interest"].append(event_data)
                print(f"  - PCA-based Event detected at frame ~{pca_transition_frame}.")

    llm_report["time_resolved_mobility_hotspots"] = {
        "window_centers": window_centers,
        "top_mobile_residues_per_window": all_top_mobile_residues
    }

    # Identify state transitions
    for i in range(len(mobility_state_labels) - 1):
        if mobility_state_labels[i] != mobility_state_labels[i+1]:
            llm_report["mobility_states_analysis"]["state_transitions"].append({
                "frame_boundary": window_centers[i],
                "from_state": int(mobility_state_labels[i]),
                "to_state": int(mobility_state_labels[i+1])
            })
    transition_indices = [i for i, s in enumerate(similarities) if s < transition_threshold]
    print(f"\n--- Multi-Phase Transition Agent found {len(transition_indices)} potential events ---")
    for i in transition_indices:
        # ... (LLM report generation logic is the same)
        transition_frame = window_centers[i]
        event_data = {
            "transition_frame_boundary": transition_frame,
            "similarity_score": round(similarities[i], 4),
            "pre_transition_phase": {
                "window_center": window_centers[i],
                "most_mobile_residues": [int(residue_ids[j]) for j in np.argsort(all_rmsf_profiles[i])[-top_n:][::-1]]
            },
            "post_transition_phase": {
                "window_center": window_centers[i+1],
                "most_mobile_residues": [int(residue_ids[j]) for j in np.argsort(all_rmsf_profiles[i+1])[-top_n:][::-1]]
            }
        }
        llm_report["events_of_interest"].append(event_data)
        print(f"  - Event detected at frame ~{transition_frame}.")

    # --- Suggest regions for cross-correlation if requested ---
    if suggest_regions:
        llm_report["suggested_cross_correlation_regions"] = []
        print("\n--- Suggested Regions for Cross-Correlation Analysis ---")
        for i, event in enumerate(llm_report["events_of_interest"]):
            pre_region_str = format_residue_list_to_ranges(event["pre_transition_phase"]["most_mobile_residues"])
            post_region_str = format_residue_list_to_ranges(event["post_transition_phase"]["most_mobile_residues"])
            
            suggestion = {
                "event_index": i,
                "transition_frame_boundary": event["transition_frame_boundary"],
                "suggested_regionA": pre_region_str,
                "suggested_regionB": post_region_str
            }
            llm_report["suggested_cross_correlation_regions"].append(suggestion)
            print(f'''  Event {i} (Frame ~{event["transition_frame_boundary"]})
    --regionA "{pre_region_str}" --regionB "{post_region_str}"''')

    # --- Save the LLM report to a JSON file ---
    json_report_path = os.path.join(summary_output_dir, f"{output_prefix}_llm_report.json")
    with open(json_report_path, 'w') as f:
        json.dump(llm_report, f, indent=2)
    print(f"\n[OUTPUT] LLM report saved to: {json_report_path}")

    # --- Data Export ---
    # 1. Line Plot Data
    overall_rmsf_per_window = np.mean(all_rmsf_profiles, axis=1)
    data_for_csv = {
        'Frame_Boundary': pd.Series(window_centers[:-1]),
        'Similarity_Score': pd.Series(similarities),
        'Frame_Center': pd.Series(window_centers),
        'Overall_Protein_RMSF': pd.Series(overall_rmsf_per_window)
    }
    df = pd.DataFrame(data_for_csv)
    csv_path = os.path.join(data_output_dir, f"{output_prefix}_plot_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"[OUTPUT] Raw data for line plots saved to: {csv_path}")
    
    # 2. Heatmap Data
    heatmap_data_path = os.path.join(data_output_dir, f"{output_prefix}_heatmap_data.txt")
    np.savetxt(heatmap_data_path, all_rmsf_profiles.T, fmt='%.4f') # Transposed to match plot orientation
    np.savetxt(os.path.join(data_output_dir, f"{output_prefix}_heatmap_residue_ids.txt"), residue_ids, fmt='%d')
    np.savetxt(os.path.join(data_output_dir, f"{output_prefix}_heatmap_window_centers.txt"), window_centers, fmt='%d')
    print(f"[OUTPUT] Raw data for heatmap saved to: {heatmap_data_path} and axis files.")

    # 3. PCA Heatmap Data
    if run_pca and len(time_resolved_pca_results) > 0:
        pca_heatmap_data_path = os.path.join(data_output_dir, f"{output_prefix}_pca_heatmap_data.txt")
        np.savetxt(pca_heatmap_data_path, time_resolved_pca_results.T, fmt='%.4f') # Transposed for plotting
        np.savetxt(os.path.join(data_output_dir, f"{output_prefix}_pca_heatmap_pc_ids.txt"), np.arange(1, time_resolved_pca_results.shape[1] + 1), fmt='%d')
        print(f"[OUTPUT] Raw data for PCA heatmap saved to: {pca_heatmap_data_path} and axis files.")

    # --- Plotting and Saving Figures ---
    print("\n--- Generating and Saving Plots ---")
    transition_frames = [event["transition_frame_boundary"] for event in llm_report["events_of_interest"]]

    # Plot 1: Heatmap
    plt.figure(figsize=(12, 8))
    plt.imshow(all_rmsf_profiles.T, aspect='auto', origin='lower', cmap='hot', extent=[min(window_centers), max(window_centers), 0, len(residue_ids)])
    plt.colorbar(label='Mobility (RMSF in Å)')
    plt.title('Dynamic Mobility Heatmap', fontsize=16)
    plt.xlabel('Frame Number (Center of Window)', fontsize=12)
    plt.ylabel('Residue Index', fontsize=12)
    for frame in transition_frames:
        plt.axvline(x=frame, color='cyan', linestyle='--', alpha=0.8, label='Similarity Transition')

    # Add lines for mobility state transitions
    state_transition_frames = []
    for i in range(len(mobility_state_labels) - 1):
        if mobility_state_labels[i] != mobility_state_labels[i+1]:
            state_transition_frames.append(window_centers[i])

    for frame in state_transition_frames:
        plt.axvline(x=frame, color='lime', linestyle=':', alpha=0.8, label='State Transition') # Use a different style/color

    # Add a legend if there are any lines
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    if by_label: # Only add legend if there are any labels
        plt.legend(by_label.values(), by_label.keys())

    heatmap_path = os.path.join(plots_output_dir, f"{output_prefix}_heatmap.png")
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[OUTPUT] Heatmap plot saved to: {heatmap_path}")

    # Plot 2: Similarity Plot
    plt.figure(figsize=(12, 6))
    plt.plot(df['Frame_Boundary'], df['Similarity_Score'], marker='o', linestyle='-')
    plt.title('Mobility Profile Similarity', fontsize=16)
    plt.xlabel('Frame Number of Boundary', fontsize=12)
    plt.ylabel('Profile Similarity (Cosine)', fontsize=12)
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle='--', alpha=0.6)
    for event in llm_report["events_of_interest"]:
        frame, score = event["transition_frame_boundary"], event["similarity_score"]
        plt.axvline(x=frame, color='r', linestyle='--', alpha=0.8)
        plt.plot(frame, score, 'rX', markersize=10)
    similarity_path = os.path.join(plots_output_dir, f"{output_prefix}_similarity.png")
    plt.savefig(similarity_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[OUTPUT] Similarity plot saved to: {similarity_path}")

    # Plot 3: Overall RMSF Plot
    plt.figure(figsize=(12, 6))
    plt.plot(df['Frame_Center'], df['Overall_Protein_RMSF'], marker='o', linestyle='-', color='green')
    plt.title('Overall Protein Mobility', fontsize=16)
    plt.xlabel('Frame Number (Center of Window)', fontsize=12)
    plt.ylabel('Average Protein RMSF (Å)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    for frame in transition_frames:
        plt.axvline(x=frame, color='r', linestyle='--', alpha=0.8)
    rmsf_plot_path = os.path.join(plots_output_dir, f"{output_prefix}_overall_rmsf.png")
    plt.savefig(rmsf_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[OUTPUT] Overall RMSF plot saved to: {rmsf_plot_path}")

    # Plot 4: Time-Resolved PCA Explained Variance
    if run_pca and len(time_resolved_pca_results) > 0:
        time_resolved_pca_results_np = np.array(time_resolved_pca_results) # Explicit conversion
        plt.figure(figsize=(12, 6))
        num_pcs = time_resolved_pca_results_np.shape[1]
        for i in range(num_pcs):
            plt.plot(window_centers, time_resolved_pca_results_np[:, i], label=f'PC{i+1}')
        plt.title('Time-Resolved PCA: Explained Variance Ratio', fontsize=16)
        plt.xlabel('Frame Number (Center of Window)', fontsize=12)
        plt.ylabel('Explained Variance Ratio', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()

        # Add lines for PCA-based transitions
        if run_pca and "pca_events_of_interest" in llm_report["time_resolved_pca_analysis"]:
            pca_transition_frames = [event["transition_frame_boundary"] for event in llm_report["time_resolved_pca_analysis"]["pca_events_of_interest"]]
            for frame in pca_transition_frames:
                plt.axvline(x=frame, color='purple', linestyle='-', alpha=0.8, label='PCA Transition')

            # Update legend to include PCA transitions
            handles, labels = plt.gca().get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            if by_label: # Only add legend if there are any labels
                plt.legend(by_label.values(), by_label.keys())

        pca_plot_path = os.path.join(plots_output_dir, f"{output_prefix}_time_resolved_pca.png")
        plt.savefig(pca_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[OUTPUT] Time-Resolved PCA plot saved to: {pca_plot_path}")

    # Plot 5: PCA Explained Variance Heatmap
    if run_pca and len(time_resolved_pca_results_np) > 0: # Ensure data exists
        plt.figure(figsize=(12, 8))
        im_pca_heatmap = plt.imshow(time_resolved_pca_results_np.T, aspect='auto', origin='lower', cmap='viridis', 
                   extent=[min(window_centers), max(window_centers), 0.5, num_pcs + 0.5])
        plt.colorbar(im_pca_heatmap, label='Explained Variance Ratio')
        plt.title('Time-Resolved PCA: Explained Variance Heatmap', fontsize=16)
        plt.xlabel('Frame Number (Center of Window)', fontsize=12)
        plt.ylabel('Principal Component', fontsize=12)
        plt.yticks(np.arange(1, num_pcs + 1), [f'PC{i}' for i in np.arange(1, num_pcs + 1)])

    # Add lines for RMSF-based transitions
    for frame in transition_frames:
        plt.axvline(x=frame, color='cyan', linestyle='--', alpha=0.8, label='RMSF Similarity Transition')

    # Add lines for PCA-based transitions
    if run_pca and "pca_events_of_interest" in llm_report["time_resolved_pca_analysis"]:
        pca_transition_frames = [event["transition_frame_boundary"] for event in llm_report["time_resolved_pca_analysis"]["pca_events_of_interest"]]
        for frame in pca_transition_frames:
            plt.axvline(x=frame, color='purple', linestyle='-', alpha=0.8, label='PCA Transition')

    # Add a legend if there are any lines
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    if by_label: # Only add legend if there are any labels
        plt.legend(by_label.values(), by_label.keys())

    pca_heatmap_path = os.path.join(plots_output_dir, f"{output_prefix}_pca_heatmap.png")
    plt.savefig(pca_heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[OUTPUT] Time-Resolved PCA Heatmap plot saved to: {pca_heatmap_path}")

    # Plot 6: Time-Resolved Mobility Hotspots Heatmap
    if len(all_top_mobile_residues) > 0:
        # Create a binary matrix for the heatmap
        # Rows: Residues, Columns: Windows
        unique_res_ids = sorted(list(set(residue_ids)))
        res_id_to_idx_map = {res_id: i for i, res_id in enumerate(unique_res_ids)}
        
        mobility_hotspot_matrix = np.zeros((len(unique_res_ids), len(window_centers)))

        for col_idx, top_res_list in enumerate(all_top_mobile_residues):
            for res_id in top_res_list:
                if res_id in res_id_to_idx_map:
                    row_idx = res_id_to_idx_map[res_id]
                    mobility_hotspot_matrix[row_idx, col_idx] = 1

        plt.figure(figsize=(12, 8))
        plt.imshow(mobility_hotspot_matrix, aspect='auto', origin='lower', cmap='binary', 
                   extent=[min(window_centers), max(window_centers), min(unique_res_ids), max(unique_res_ids)])
        plt.colorbar(label='Top Mobile (1) / Not Top Mobile (0)')
        plt.title('Time-Resolved Mobility Hotspots', fontsize=16)
        plt.xlabel('Frame Number (Center of Window)', fontsize=12)
        plt.ylabel('Residue Index', fontsize=12)

        # Add lines for RMSF-based transitions
        for frame in transition_frames:
            plt.axvline(x=frame, color='cyan', linestyle='--', alpha=0.8, label='RMSF Similarity Transition')

        # Add lines for PCA-based transitions
        if run_pca and "pca_events_of_interest" in llm_report["time_resolved_pca_analysis"]:
            pca_transition_frames = [event["transition_frame_boundary"] for event in llm_report["time_resolved_pca_analysis"]["pca_events_of_interest"]]
            for frame in pca_transition_frames:
                plt.axvline(x=frame, color='purple', linestyle='-', alpha=0.8, label='PCA Transition')

        # Add a legend if there are any lines
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        if by_label: # Only add legend if there are any labels
            plt.legend(by_label.values(), by_label.keys())

        mobility_hotspots_path = os.path.join(plots_output_dir, f"{output_prefix}_mobility_hotspots.png")
        plt.savefig(mobility_hotspots_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[OUTPUT] Time-Resolved Mobility Hotspots plot saved to: {mobility_hotspots_path}")

    print("\nAnalysis complete.")

