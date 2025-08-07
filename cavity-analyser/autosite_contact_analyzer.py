# autosite_contact_analyzer.py
import sys
import os
import json
import argparse
import numpy as np
from scipy.spatial import cKDTree
from common_utils import calculate_cavity_properties

def parse_pdb_for_contacts(pdb_file):
    """Parses ATOM lines to get coordinates, residue info, and atom names."""
    try:
        coords, residue_info, atom_names = [], [], []
        with open(pdb_file, 'r') as f:
            for line in f:
                if line.startswith('ATOM'):
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                    residue_info.append(f"{line[17:20].strip()}-{line[22:26].strip()}-{line[21:22].strip()}")
                    atom_names.append(line[12:16].strip())
    except (IOError, ValueError) as e:
        print(f"Error: Could not read or parse file {pdb_file}. {e}", file=sys.stderr)
        return None, None, None
    return np.array(coords), residue_info, atom_names

def parse_ligand_pdb_for_geometry(pdb_file):
    """Parses ATOM/HETATM lines for coordinates."""
    try:
        coords = []
        with open(pdb_file, 'r') as f:
            for line in f:
                if line.startswith(('ATOM', 'HETATM')):
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    except (IOError, ValueError) as e:
        print(f"Error: Could not read or parse ligand file {pdb_file}. {e}", file=sys.stderr)
        return None
    return np.array(coords) if coords else None

def main():
    parser = argparse.ArgumentParser(description="Analyzes cavities from Autosite pseudoligand files.")
    parser.add_argument('--receptor', required=True, help="Path to the receptor PDB file.")
    parser.add_argument('--prefix', default="", help="Prefix for pseudoligand PDB files.")
    parser.add_argument('--suffix', default=".pdb", help="Suffix for pseudoligand PDB files.")
    parser.add_argument('--distance', type=float, required=True, help="Contact distance in Angstroms.")
    args = parser.parse_args()

    if not os.path.exists(args.receptor):
        print(f"Error: Receptor file not found at '{args.receptor}'", file=sys.stderr)
        sys.exit(1)
    try:
        pseudoligand_files = [f for f in os.listdir('.') if f.startswith(args.prefix) and '_fp_' in f and f.endswith(args.suffix)]
        if not pseudoligand_files:
            print(f"Error: No pseudoligand files found with prefix='{args.prefix}' and suffix='{args.suffix}' in CWD.", file=sys.stderr)
            sys.exit(1)
    except FileNotFoundError:
        print("Error: Could not list files in the current directory.", file=sys.stderr)
        sys.exit(1)

    base_name = os.path.splitext(os.path.basename(args.receptor))[0]
    json_output_filename = f"{base_name}_cavity_analysis.json"

    receptor_coords, receptor_res_info, receptor_atom_names = parse_pdb_for_contacts(args.receptor)
    if receptor_coords is None or len(receptor_coords) == 0:
        sys.exit(1)

    # Filter for sidechain atoms only, excluding glycine residues entirely
    sidechain_indices = [
        i for i, (name, res_info) in enumerate(zip(receptor_atom_names, receptor_res_info))
        if name not in ['N', 'CA', 'C', 'O'] and not res_info.startswith('GLY')
    ]
    sidechain_coords = receptor_coords[sidechain_indices]
    sidechain_res_info = [receptor_res_info[i] for i in sidechain_indices]

    if len(sidechain_coords) == 0:
        print("Warning: No sidechain atoms found to analyze in the receptor PDB (after excluding Glycine).", file=sys.stderr)
        # Create an empty JSON file and exit gracefully
        with open(json_output_filename, 'w') as f_json:
            json.dump({}, f_json)
        sys.exit(0)

    receptor_tree = cKDTree(sidechain_coords)
    json_results = {}

    for ligand_file in sorted(pseudoligand_files):
        ligand_coords = parse_ligand_pdb_for_geometry(ligand_file)
        if ligand_coords is None or len(ligand_coords) == 0:
            continue

        volume, surface_area = calculate_cavity_properties(ligand_coords)
        indices_list = receptor_tree.query_ball_point(ligand_coords, r=args.distance, p=2)
        contact_residues = sorted(list({sidechain_res_info[index] for indices in indices_list for index in indices}))

        json_results[ligand_file] = {
            'volume_A3': round(volume, 2),
            'surface_area_A2': round(surface_area, 2),
            'contact_residue_count': len(contact_residues),
            'contacting_residues': contact_residues
        }

    with open(json_output_filename, 'w') as f_json:
        json.dump(json_results, f_json, indent=4)

if __name__ == "__main__":
    main()