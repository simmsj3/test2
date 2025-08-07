import os
import json
import numpy as np
import logging
import matplotlib.pyplot as plt
import seaborn as sns

# Define amino acid classifications
POLAR_AMINO_ACIDS = ['S', 'T', 'N', 'Q', 'C', 'U', 'G', 'P', 'H', 'Y', 'W']
NONPOLAR_AMINO_ACIDS = ['A', 'V', 'L', 'I', 'M', 'F', 'W', 'P', 'G'] # Note: W and P can be tricky, but generally considered nonpolar in many contexts
CHARGED_AMINO_ACIDS = ['D', 'E', 'K', 'R', 'H']

def summarize_dielectrics(config):
    logging.info("Starting dielectric summary analysis...")

    dielectric_input_directory = config['dielectric_analysis_output_dir']
    output_summary_path = os.path.join(dielectric_input_directory, "dielectric_summary.json")
    output_plot_path = os.path.join(dielectric_input_directory, "dielectric_heatmap.png")

    # Get SD threshold from config, default to 1.0 if not found
    sd_threshold = config.get('dielectric_analysis', {}).get('dielectric_sd_threshold', 1.0)

    all_residue_data = {}
    snapshot_dielectrics_list = [] # List to store dielectric values for plotting
    residue_order = [] # To maintain residue order for plotting

    # 1. Read all dielectric JSON files
    json_files = sorted([f for f in os.listdir(dielectric_input_directory) if f.endswith("_dielectric.json")])

    if not json_files:
        logging.warning(f"No _dielectric.json files found in {dielectric_input_directory}. Skipping summary.")
        return

    for frame_idx, json_file in enumerate(json_files):
        file_path = os.path.join(dielectric_input_directory, json_file)
        with open(file_path, 'r') as f:
            data = json.load(f)
            current_frame_dielectrics = {}
            for res_id_str, res_info in data.items():
                res_id = int(res_id_str) # Ensure residue ID is an integer
                dielectric_value = res_info['dielectric_value']
                amino_acid = res_info['amino_acid']

                if res_id not in all_residue_data:
                    all_residue_data[res_id] = {
                        'amino_acid': amino_acid,
                        'dielectric_values': []
                    }
                    residue_order.append(res_id) # Add to order when first encountered
                all_residue_data[res_id]['dielectric_values'].append(dielectric_value)
                current_frame_dielectrics[res_id] = dielectric_value
            snapshot_dielectrics_list.append(current_frame_dielectrics)

    # Ensure residue_order is sorted numerically
    residue_order = sorted(list(set(residue_order)))

     # Use set to get unique, then sort

    summary_results = {
        "overall_protein_dielectric_stats": {},
        "polar_in_low_dielectric": [],
        "nonpolar_in_high_dielectric": [],
        "stable_dielectric_residues": [],
        "dynamic_dielectric_residues": []
    }

    # 2. Calculate mean and SD for each snapshot and overall
    all_values_flat = []
    frame_means = []
    frame_stds = []
    for frame_data in snapshot_dielectrics_list:
        frame_values = [frame_data[res_id] for res_id in residue_order if res_id in frame_data]
        if frame_values:
            all_values_flat.extend(frame_values)
            frame_means.append(np.mean(frame_values))
            frame_stds.append(np.std(frame_values))
        else:
            frame_means.append(np.nan) # Handle empty frames
            frame_stds.append(np.nan) # Handle empty frames

    if all_values_flat:
        summary_results["overall_protein_dielectric_stats"] = {
            "mean": np.mean(all_values_flat),
            "std_dev": np.std(all_values_flat)
        }
    else:
        logging.warning("No dielectric values found across all snapshots for overall stats.")
        # Return early if no data to process further
        with open(output_summary_path, 'w') as f:
            json.dump(summary_results, f, indent=4)
        logging.info(f"Dielectric summary saved to {output_summary_path}")
        return

    # Prepare data for plotting (deviation from frame mean in SDs)
    plot_data = np.full((len(residue_order), len(json_files)), np.nan) # Initialize with NaN

    for frame_idx, frame_data in enumerate(snapshot_dielectrics_list):
        if not np.isnan(frame_means[frame_idx]) and not np.isnan(frame_stds[frame_idx]):
            for res_idx, res_id in enumerate(residue_order):
                if res_id in frame_data:
                    if frame_stds[frame_idx] != 0:
                        deviation_in_sd = (frame_data[res_id] - frame_means[frame_idx]) / frame_stds[frame_idx]
                    else:
                        deviation_in_sd = 0 # If std is 0, no deviation
                    plot_data[res_idx, frame_idx] = deviation_in_sd

    # 3. Analyze individual residues
    for res_id in residue_order:
        if res_id not in all_residue_data: continue # Should not happen if residue_order is from all_residue_data keys

        res_data = all_residue_data[res_id]
        amino_acid = res_data['amino_acid']
        dielectric_values = np.array(res_data['dielectric_values'])

        if len(dielectric_values) == 0: continue

        mean_res_dielectric = np.mean(dielectric_values)
        std_res_dielectric = np.std(dielectric_values)
        range_res_dielectric = np.max(dielectric_values) - np.min(dielectric_values)

        protein_mean = summary_results["overall_protein_dielectric_stats"]["mean"]
        protein_std = summary_results["overall_protein_dielectric_stats"]["std_dev"]

        # Polar in low dielectric (mean_res_dielectric < protein_mean - sd_threshold * protein_std)
        if (amino_acid in POLAR_AMINO_ACIDS or amino_acid in CHARGED_AMINO_ACIDS) and \
           mean_res_dielectric < (protein_mean - sd_threshold * protein_std):
            summary_results["polar_in_low_dielectric"].append({
                "residue_id": res_id,
                "amino_acid": amino_acid,
                "mean_dielectric": mean_res_dielectric,
                "protein_mean": protein_mean,
                "protein_std": protein_std,
                "deviation_from_mean_sd": (mean_res_dielectric - protein_mean) / protein_std if protein_std != 0 else 0
            })
        
        # Non-polar in high dielectric (mean_res_dielectric > protein_mean + sd_threshold * protein_std)
        if (amino_acid in NONPOLAR_AMINO_ACIDS) and \
           mean_res_dielectric > (protein_mean + sd_threshold * protein_std):
            summary_results["nonpolar_in_high_dielectric"].append({
                "residue_id": res_id,
                "amino_acid": amino_acid,
                "mean_dielectric": mean_res_dielectric,
                "protein_mean": protein_mean,
                "protein_std": protein_std,
                "deviation_from_mean_sd": (mean_res_dielectric - protein_mean) / protein_std if protein_std != 0 else 0
            })

        # Stable vs. Dynamic dielectric environments
        # Thresholds can be adjusted based on typical dielectric variations
        if range_res_dielectric < 2.0 and std_res_dielectric < 1.0: # Example thresholds
            summary_results["stable_dielectric_residues"].append({
                "residue_id": res_id,
                "amino_acid": amino_acid,
                "mean_dielectric": mean_res_dielectric,
                "std_dev_over_time": std_res_dielectric,
                "range_over_time": range_res_dielectric
            })
        elif range_res_dielectric > 5.0 or std_res_dielectric > 2.0: # Example thresholds
            summary_results["dynamic_dielectric_residues"].append({
                "residue_id": res_id,
                "amino_acid": amino_acid,
                "mean_dielectric": mean_res_dielectric,
                "std_dev_over_time": std_res_dielectric,
                "range_over_time": range_res_dielectric
            })

    # Save the summary
    with open(output_summary_path, 'w') as f:
        json.dump(summary_results, f, indent=4)
    logging.info(f"Dielectric summary saved to {output_summary_path}")

    # 4. Generate and save the heatmap plot
    if plot_data.size > 0 and not np.all(np.isnan(plot_data)):
        # Reverse residue_order and plot_data for y-axis to increase from bottom to top
        residue_order.reverse()
        plot_data = plot_data[::-1, :]

        logging.info(f"Plot data stats: Min={np.nanmin(plot_data):.2f}, Max={np.nanmax(plot_data):.2f}, Mean={np.nanmean(plot_data):.2f}, Std={np.nanstd(plot_data):.2f}")
        plt.figure(figsize=(12, 8))
        ax = sns.heatmap(plot_data, cmap='coolwarm', center=0, yticklabels=residue_order, vmin=-3, vmax=3)
        
        # Set x-axis ticks to intervals of 10
        frame_ticks = np.arange(0, len(json_files), 10)
        ax.set_xticks(frame_ticks)
        ax.set_xticklabels(frame_ticks)

        # Set y-axis ticks to intervals of 20
        # Find the indices in residue_order that are multiples of 20
        residue_tick_indices = [i for i, res_id in enumerate(residue_order) if res_id % 20 == 0]
        residue_tick_labels = [res_id for i, res_id in enumerate(residue_order) if res_id % 20 == 0]
        ax.set_yticks(residue_tick_indices)
        ax.set_yticklabels(residue_tick_labels)

        plt.title('Residue Dielectric Deviation from Frame Mean (in Standard Deviations)')
        plt.xlabel('Frame Number')
        plt.ylabel('Residue ID')
        plt.tight_layout()
        plt.savefig(output_plot_path)
        plt.close()
        logging.info(f"Dielectric heatmap saved to {output_plot_path}")
    else:
        logging.warning("No valid data to plot dielectric heatmap.")

    # 5. Generate and save the average dielectric per frame plot
    output_avg_dielectric_plot_path = os.path.join(dielectric_input_directory, "average_dielectric_per_frame.png")
    if frame_means and not np.all(np.isnan(frame_means)):
        plt.figure(figsize=(12, 6))
        plt.plot(np.arange(len(frame_means)), frame_means, marker='o', linestyle='-')
        plt.title('Average Protein Dielectric Per Frame')
        plt.xlabel('Frame Number')
        plt.ylabel('Average Dielectric Value')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(output_avg_dielectric_plot_path)
        plt.close()
        logging.info(f"Average dielectric per frame plot saved to {output_avg_dielectric_plot_path}")
    else:
        logging.warning("No valid data to plot average dielectric per frame.")