import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def analyze_secondary_structure_dynamics(json_directory, output_directory):
    """
    Analyzes the dynamics of secondary structure from a series of JSON files,
    creates a heatmap, and saves the dynamic data.
    """
    # --- 1. Load Data ---
    all_data = []
    file_list = sorted([f for f in os.listdir(json_directory) if f.endswith('_ss.json')])

    if not file_list:
        print(f"No JSON files found in {json_directory}")
        return

    for filename in file_list:
        frame_number = int(filename.split('_')[0].replace('file', ''))
        filepath = os.path.join(json_directory, filename)
        with open(filepath, 'r') as f:
            data = json.load(f)
            for chain_id, residues in data.items():
                for residue in residues:
                    all_data.append({
                        'frame': frame_number,
                        'chain': chain_id,
                        'residue_number': residue['residue_number'],
                        'secondary_structure': residue['secondary_structure'],
                        'mesostate': residue['mesostate']
                    })

    df = pd.DataFrame(all_data)
    if df.empty:
        print("No data could be loaded from JSON files.")
        return

    # --- 2. Analyze Dynamics ---
    ss_dynamics = df.pivot_table(index='residue_number', columns='frame', values='secondary_structure', aggfunc='first')
    mesostate_dynamics = df.pivot_table(index='residue_number', columns='frame', values='mesostate', aggfunc='first')

    # --- 3. Save Results ---
    output_ss_csv_path = os.path.join(output_directory, 'secondary_structure_dynamics.csv')
    ss_dynamics.to_csv(output_ss_csv_path)
    print(f"Saved secondary structure dynamics to {output_ss_csv_path}")

    output_meso_csv_path = os.path.join(output_directory, 'mesostate_dynamics.csv')
    mesostate_dynamics.to_csv(output_meso_csv_path)
    print(f"Saved mesostate dynamics to {output_meso_csv_path}")

    # --- 4. Plotting ---
    # Define a mapping from secondary structure to a numerical value for plotting
    ss_map = {
        'H': 8, 'G': 7, 'I': 6,  # Helices
        'E': 5, 'B': 4,          # Strands
        'T': 3, 'S': 2,          # Turns/Bends
        'P': 1, 'C': 0           # Other
    }
    
    # Convert the secondary structure characters to numbers for plotting
    numeric_ss_dynamics = ss_dynamics.applymap(lambda x: ss_map.get(x, -1))

    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(20, 12))
    sns.heatmap(numeric_ss_dynamics, cmap='viridis', cbar=False, ax=ax)

    ax.set_title('Secondary Structure Dynamics Over Time', fontsize=20, pad=20)
    ax.set_xlabel('Frame Number', fontsize=16, labelpad=15)
    ax.set_ylabel('Residue Number', fontsize=16, labelpad=15)
    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')

    # Create a custom color bar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cmap = plt.get_cmap('viridis', np.max(list(ss_map.values())) + 1)
    bounds = list(ss_map.values())
    bounds.sort()
    
    # This is a simplified way to create the color bar without getting too complex
    # For a more accurate representation, a BoundaryNorm would be used.
    ticks = np.linspace(min(bounds), max(bounds), len(bounds))
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap), cax=cbar_ax, ticks=ticks)
    cbar.set_ticklabels(list(ss_map.keys()))
    cbar.ax.tick_params(colors='white', labelsize=12)
    cbar.set_label('Secondary Structure Type', rotation=270, labelpad=25, color='white', fontsize=14)

    plt.tight_layout(rect=[0, 0, 0.9, 1])
    output_plot_path = os.path.join(output_directory, 'secondary_structure_dynamics.png')
    plt.savefig(output_plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved secondary structure dynamics heatmap to {output_plot_path}")

if __name__ == '__main__':
    json_directory = "/home/jsimms/linux/agent-toolsv2/combined/analysis_output/protein_dynamics_run/secondary_structure_results"
    output_directory = "/home/jsimms/linux/agent-toolsv2/combined/analysis_output/protein_dynamics_run/secondary_structure_results"
    analyze_secondary_structure_dynamics(json_directory, output_directory)
