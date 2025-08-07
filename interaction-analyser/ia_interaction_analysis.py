import sys
import os
import numpy as np
import json
import argparse
try:
    import yaml
except ImportError:
    print("PyYAML is not installed. Please install it using: pip install PyYAML")
    sys.exit(1)
from scipy.spatial import KDTree
from collections import defaultdict
from itertools import combinations

# --- Analysis Parameters ---
INTERACTION_PARAMS = {
    'hydrogen_bond': {'dist_cutoff': 3.5, 'angle_cutoff': 120},
    'water_mediated_hydrogen_bond': {'dist_cutoff': 3.5, 'angle_cutoff': 120},
    'salt_bridge': {'dist_cutoff': 4.0},
    'pi_pi': {'dist_cutoff': 7.0, 'angle_parallel_cutoff': 30, 'angle_t_shape_cutoff': 30},
    'pi_cation': {'dist_cutoff': 6.0},
    'pi_anion': {'dist_cutoff': 5.0},
    'hydrophobic': {'dist_cutoff': 5.0}
}


# --- Custom Data Structures ---

class Atom:
    """A simple class to hold atom data."""
    def __init__(self, name, coord, element):
        self.name, self.coord, self.element = name, np.array(coord, dtype=float), element
    def get_coord(self): return self.coord

class Residue:
    """A simple class to hold residue data and its atoms."""
    def __init__(self, resname, res_id, chain_id):
        self.resname, self.id, self.chain_id, self.atoms = resname, res_id, chain_id, {}
    def __getitem__(self, key): return self.atoms[key]
    def __contains__(self, key): return key in self.atoms
    def get_resname(self): return self.resname

# --- Config Loader ---
def load_config(config_file='config.yaml'):
    """Loads the YAML configuration file."""
    try:
        with open(config_file, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Error: Configuration file '{config_file}' not found.")
        return None
    except yaml.YAMLError as e:
        print(f"Error parsing YAML file: {e}")
        return None

# --- Custom PDB Parser ---

def parse_pdb(filename):
    """
    Parses a PDB file for protein residues and water molecules.
    Returns (protein_residues, water_residues, has_hydrogens).
    """
    protein_residues, water_residues, has_hydrogens, water_names = {}, {}, False, {"HOH", "WAT"}
    try:
        with open(filename, 'r') as pdb_file:
            for line in pdb_file:
                if line.startswith(("ATOM", "HETATM")):
                    try:
                        res_name, res_id, chain_id = line[17:20].strip(), int(line[22:26]), line[21]
                        residue_key, target_dict = (chain_id, res_id), water_residues if res_name in water_names else protein_residues
                        if residue_key not in target_dict: target_dict[residue_key] = Residue(res_name, res_id, chain_id)
                        atom_name, x, y, z = line[12:16].strip(), float(line[30:38]), float(line[38:46]), float(line[46:54])
                        element = atom_name.lstrip('0123456789 ')[0]
                        if element == 'H': has_hydrogens = True
                        target_dict[residue_key].atoms[atom_name] = Atom(atom_name, [x, y, z], element)
                    except (ValueError, IndexError): continue
    except FileNotFoundError:
        print(f"Error: PDB file not found at '{filename}'"); return None, None, False
    return list(protein_residues.values()), list(water_residues.values()), has_hydrogens


# --- Geometric Helper Functions ---
def calculate_distance(atom1, atom2): return np.linalg.norm(atom1.get_coord() - atom2.get_coord())
def calculate_angle(atom1, atom2, atom3):
    v1, v2 = atom1.get_coord() - atom2.get_coord(), atom3.get_coord() - atom2.get_coord()
    norm_v1_v2 = np.linalg.norm(v1) * np.linalg.norm(v2)
    return np.degrees(np.arccos(np.clip(np.dot(v1, v2) / norm_v1_v2, -1.0, 1.0))) if norm_v1_v2 > 0 else 0.0
def get_ring_centroid(residue):
    aromatic_atoms = {'PHE': ['CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ'], 'TYR': ['CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ'],'TRP': ['CG', 'CD1', 'CD2', 'NE1', 'CE2', 'CE3', 'CZ2', 'CZ3', 'CH2'], 'HIS': ['CG', 'ND1', 'CD2', 'CE1', 'NE2']}
    atom_list = [residue[name] for name in aromatic_atoms.get(residue.get_resname(), []) if name in residue]
    return np.mean([atom.get_coord() for atom in atom_list], axis=0) if atom_list else None
def get_ring_normal(residue):
    aromatic_plane_atoms = {'PHE': ('CG', 'CD1', 'CE2'), 'TYR': ('CG', 'CD1', 'CE2'),'TRP': ('CD2', 'CE2', 'CZ2'), 'HIS': ('CG', 'ND1', 'CE1')}
    if residue.get_resname() not in aromatic_plane_atoms: return None
    p1_id, p2_id, p3_id = aromatic_plane_atoms[residue.get_resname()]
    try:
        p1, p2, p3 = residue[p1_id].get_coord(), residue[p2_id].get_coord(), residue[p3_id].get_coord()
        normal = np.cross(p2 - p1, p3 - p1)
        norm_val = np.linalg.norm(normal)
        return normal / norm_val if norm_val > 0 else None
    except KeyError: return None
def get_sidechain_center_of_mass(residue):
    hydrophobic_atoms = {'ALA': ['CB'], 'VAL': ['CB', 'CG1', 'CG2'], 'LEU': ['CG', 'CD1', 'CD2'], 'ILE': ['CG1', 'CG2', 'CD1'], 'PRO': ['CB', 'CG', 'CD'], 'MET': ['CG', 'SD', 'CE'], 'PHE': ['CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ'],'TRP': ['CG', 'CD1', 'CD2', 'NE1', 'CE2', 'CE3', 'CZ2', 'CZ3', 'CH2']}
    atom_list = [residue[name] for name in hydrophobic_atoms.get(residue.get_resname(), []) if name in residue]
    return np.mean([atom.get_coord() for atom in atom_list], axis=0) if atom_list else None


# --- KD-Tree Optimized Interaction Functions ---

def find_hydrogen_bonds(residues, has_hydrogens, params):
    h_bonds, dist_cutoff, angle_cutoff = [], params['dist_cutoff'], params['angle_cutoff']
    donor_defs = {'LYS': ['NZ'], 'ARG': ['NE', 'NH1', 'NH2'], 'TRP': ['NE1'], 'ASN': ['ND2'],'GLN': ['NE2'], 'HIS': ['ND1', 'NE2'], 'SER': ['OG'], 'THR': ['OG1'], 'TYR': ['OH']}
    acceptor_defs = {'ASP': ['OD1', 'OD2'], 'GLU': ['OE1', 'OE2'], 'ASN': ['OD1'], 'GLN': ['OE1'],'HIS': ['ND1', 'NE2'], 'SER': ['OG'], 'THR': ['OG1'], 'TYR': ['OH'], 'MET': ['SD']}
    donors, acceptors = [], []
    for res in residues:
        res_name = res.get_resname()
        if res_name in donor_defs:
            for n in donor_defs[res_name]:
                if n in res: donors.append({'atom': res[n], 'res': res, 'type': 'Sidechain'})
        if res_name in acceptor_defs:
            for n in acceptor_defs[res_name]:
                if n in res: acceptors.append({'atom': res[n], 'res': res, 'type': 'Sidechain'})
        if 'N' in res: donors.append({'atom': res['N'], 'res': res, 'type': 'Backbone'})
        if 'O' in res: acceptors.append({'atom': res['O'], 'res': res, 'type': 'Backbone'})
    if not donors or not acceptors: return []
    acceptor_tree = KDTree([acc['atom'].get_coord() for acc in acceptors])
    for donor in donors:
        donor_res, donor_atom = donor['res'], donor['atom']
        for i in acceptor_tree.query_ball_point(donor_atom.get_coord(), r=dist_cutoff):
            acceptor, acceptor_res = acceptors[i], acceptors[i]['res']
            if (donor_res.id == acceptor_res.id and donor_res.chain_id == acceptor_res.chain_id) or \
               (abs(donor_res.id - acceptor_res.id) < 2 and donor_res.chain_id == acceptor_res.chain_id):
                continue
            dist = calculate_distance(donor_atom, acceptor['atom'])
            if has_hydrogens:
                for atom in donor_res.atoms.values():
                    if atom.element == 'H' and calculate_distance(donor_atom, atom) < 1.2:
                        angle = calculate_angle(donor_atom, atom, acceptor['atom'])
                        if angle > angle_cutoff: h_bonds.append((donor_res, acceptor_res, dist, angle, f"{donor['type']}-{acceptor['type']}")); break
            else: h_bonds.append((donor_res, acceptor_res, dist, None, f"{donor['type']}-{acceptor['type']}"))
    return list(set(h_bonds))

def find_water_mediated_h_bonds(protein_residues, water_residues, has_hydrogens, params):
    if not water_residues or not has_hydrogens: return []
    dist_cutoff, angle_cutoff, protein_water_bonds = params['dist_cutoff'], params['angle_cutoff'], defaultdict(list)
    donor_defs = {'LYS': ['NZ'], 'ARG': ['NE', 'NH1', 'NH2'], 'TRP': ['NE1'], 'ASN': ['ND2'],'GLN': ['NE2'], 'HIS': ['ND1', 'NE2'], 'SER': ['OG'], 'THR': ['OG1'], 'TYR': ['OH']}
    acceptor_defs = {'ASP': ['OD1', 'OD2'], 'GLU': ['OE1', 'OE2'], 'ASN': ['OD1'], 'GLN': ['OE1'],'HIS': ['ND1', 'NE2'], 'SER': ['OG'], 'THR': ['OG1'], 'TYR': ['OH'], 'MET': ['SD']}
    protein_donors, protein_acceptors = [], []
    for res in protein_residues:
        res_name = res.get_resname()
        if res_name in donor_defs:
            for n in donor_defs[res_name]:
                if n in res: protein_donors.append({'atom': res[n], 'res': res})
        if res_name in acceptor_defs:
            for n in acceptor_defs[res_name]:
                if n in res: protein_acceptors.append({'atom': res[n], 'res': res})
        if 'N' in res: protein_donors.append({'atom': res['N'], 'res': res})
        if 'O' in res: protein_acceptors.append({'atom': res['O'], 'res': res})
    water_donors = [{'atom': atom, 'res': res} for res in water_residues for atom in res.atoms.values() if atom.element == 'H']
    water_acceptors = [{'atom': atom, 'res': res} for res in water_residues for atom in res.atoms.values() if atom.element == 'O']
    if protein_donors and water_acceptors:
        water_acceptor_tree = KDTree([wa['atom'].get_coord() for wa in water_acceptors])
        for p_donor in protein_donors:
            for i in water_acceptor_tree.query_ball_point(p_donor['atom'].get_coord(), r=dist_cutoff):
                for h_atom in p_donor['res'].atoms.values():
                    if h_atom.element == 'H' and calculate_distance(p_donor['atom'], h_atom) < 1.2:
                        if calculate_angle(p_donor['atom'], h_atom, water_acceptors[i]['atom']) > angle_cutoff:
                            protein_water_bonds[(water_acceptors[i]['res'].chain_id, water_acceptors[i]['res'].id)].append(p_donor['res']); break
    if water_donors and protein_acceptors:
        protein_acceptor_tree = KDTree([pa['atom'].get_coord() for pa in protein_acceptors])
        for w_donor in water_donors:
            water_oxygen = next((atom for atom in w_donor['res'].atoms.values() if atom.element == 'O'), None)
            if water_oxygen is None: continue
            for i in protein_acceptor_tree.query_ball_point(w_donor['atom'].get_coord(), r=dist_cutoff):
                if calculate_angle(water_oxygen, w_donor['atom'], protein_acceptors[i]['atom']) > angle_cutoff:
                     protein_water_bonds[(w_donor['res'].chain_id, w_donor['res'].id)].append(protein_acceptors[i]['res'])
    mediated_bonds = []
    for water_key, bound_residues in protein_water_bonds.items():
        unique_bound_residues = sorted(list(set(bound_residues)), key=lambda r: (r.chain_id, r.id))
        if len(unique_bound_residues) >= 2:
            water_residue = next(wr for wr in water_residues if (wr.chain_id, wr.id) == water_key)
            for res1, res2 in combinations(unique_bound_residues, 2):
                mediated_bonds.append((res1, res2, water_residue))
    return list(set(mediated_bonds))

def find_salt_bridges(residues, params):
    salt_bridges, cutoff = [], params['dist_cutoff']
    pos_defs = {'LYS': ['NZ'], 'ARG': ['NH1', 'NH2'], 'HIS': ['ND1', 'NE2']}; neg_defs = {'ASP': ['OD1', 'OD2'], 'GLU': ['OE1', 'OE2']}
    pos_atoms = [{'atom': res[n], 'res': res} for res in residues if res.get_resname() in pos_defs for n in pos_defs[res.get_resname()] if n in res]
    neg_atoms = [{'atom': res[n], 'res': res} for res in residues if res.get_resname() in neg_defs for n in neg_defs[res.get_resname()] if n in res]
    if not pos_atoms or not neg_atoms: return []
    neg_tree = KDTree([a['atom'].get_coord() for a in neg_atoms])
    for pos_item in pos_atoms:
        for i in neg_tree.query_ball_point(pos_item['atom'].get_coord(), r=cutoff):
            neg_item = neg_atoms[i]
            if pos_item['res'].id != neg_item['res'].id or pos_item['res'].chain_id != neg_item['res'].chain_id:
                dist = calculate_distance(pos_item['atom'], neg_item['atom']); salt_bridges.append((pos_item['res'], neg_item['res'], dist))
    return list(set(salt_bridges))

def find_pi_system_interactions(residues, params_pi_pi, params_pi_cation, params_pi_anion):
    pi_pi_interactions, pi_cation_interactions, pi_anion_interactions = [], [], []
    aromatic_residues = [{'res': r, 'centroid': get_ring_centroid(r), 'normal': get_ring_normal(r)} for r in residues if r.get_resname() in ['PHE', 'TYR', 'TRP', 'HIS']]
    aromatic_residues = [r for r in aromatic_residues if r['centroid'] is not None and r['normal'] is not None]
    cation_defs = {'LYS': ['NZ'], 'ARG': ['NH1', 'NH2']}; anion_defs = {'ASP': ['OD1', 'OD2'], 'GLU': ['OE1', 'OE2']}
    cations = [{'atom': res[n], 'res': res} for res in residues if res.get_resname() in cation_defs for n in cation_defs[res.get_resname()] if n in res]
    anions = [{'atom': res[n], 'res': res} for res in residues if res.get_resname() in anion_defs for n in anion_defs[res.get_resname()] if n in res]
    if not aromatic_residues: return [], [], []
    aro_tree = KDTree([r['centroid'] for r in aromatic_residues])
    for i, j in aro_tree.query_pairs(r=params_pi_pi['dist_cutoff']):
        res1, res2 = aromatic_residues[i], aromatic_residues[j]; dist = np.linalg.norm(res1['centroid'] - res2['centroid']); angle = np.degrees(np.arccos(np.clip(np.dot(res1['normal'], res2['normal']), -1.0, 1.0)))
        if angle < params_pi_pi['angle_parallel_cutoff'] or abs(angle - 180) < params_pi_pi['angle_parallel_cutoff']: pi_pi_interactions.append((res1['res'], res2['res'], "Parallel-displaced", dist, angle))
        elif abs(angle - 90) < params_pi_pi['angle_t_shape_cutoff']: pi_pi_interactions.append((res1['res'], res2['res'], "T-shaped", dist, angle))
    def get_ion_pi_angle(ion_coord, pi_centroid, pi_normal):
        vec = ion_coord - pi_centroid; norm_vec = np.linalg.norm(vec)
        if norm_vec == 0: return None
        return np.degrees(np.arccos(np.clip(np.dot(pi_normal, vec) / norm_vec, -1.0, 1.0)))
    if cations:
        cation_tree = KDTree([c['atom'].get_coord() for c in cations])
        for i, j_list in enumerate(cation_tree.query_ball_tree(aro_tree, r=params_pi_cation['dist_cutoff'])):
            for j in j_list:
                dist = np.linalg.norm(aromatic_residues[j]['centroid'] - cations[i]['atom'].get_coord())
                angle = get_ion_pi_angle(cations[i]['atom'].get_coord(), aromatic_residues[j]['centroid'], aromatic_residues[j]['normal'])
                pi_cation_interactions.append((aromatic_residues[j]['res'], cations[i]['res'], dist, angle))
    if anions:
        anion_tree = KDTree([a['atom'].get_coord() for a in anions])
        for i, j_list in enumerate(anion_tree.query_ball_tree(aro_tree, r=params_pi_anion['dist_cutoff'])):
            for j in j_list:
                dist = np.linalg.norm(aromatic_residues[j]['centroid'] - anions[i]['atom'].get_coord())
                angle = get_ion_pi_angle(anions[i]['atom'].get_coord(), aromatic_residues[j]['centroid'], aromatic_residues[j]['normal'])
                pi_anion_interactions.append((aromatic_residues[j]['res'], anions[i]['res'], dist, angle))
    return pi_pi_interactions, pi_cation_interactions, pi_anion_interactions

def find_hydrophobic_interactions(residues, params):
    hydrophobic, cutoff = [], params['dist_cutoff']
    hydro_res = [{'res': r, 'com': get_sidechain_center_of_mass(r)} for r in residues if r.get_resname() in ['ALA', 'VAL', 'LEU', 'ILE', 'PRO', 'MET', 'PHE', 'TRP']]
    hydro_res = [r for r in hydro_res if r['com'] is not None]
    if not hydro_res: return []
    com_tree = KDTree([r['com'] for r in hydro_res])
    for i, j in com_tree.query_pairs(r=cutoff):
        res1, res2 = hydro_res[i]['res'], hydro_res[j]['res']; dist = np.linalg.norm(hydro_res[i]['com'] - hydro_res[j]['com']); hydrophobic.append((res1, res2, dist))
    return hydrophobic


# --- Main Analysis and Output Functions ---

def analyze_and_get_data(input_file, interaction_params):
    """Parses PDB and finds all interactions, returning the data."""
    protein_residues, water_residues, has_hydrogens = parse_pdb(input_file)
    if protein_residues is None: return None, False
    pi_pi, pi_cation, pi_anion = find_pi_system_interactions(
        protein_residues, interaction_params['pi_pi'], interaction_params['pi_cation'], interaction_params['pi_anion']
    )
    all_interactions = {
        'h_bonds': find_hydrogen_bonds(protein_residues, has_hydrogens, interaction_params['hydrogen_bond']),
        'water_bridges': find_water_mediated_h_bonds(protein_residues, water_residues, has_hydrogens, interaction_params['water_mediated_hydrogen_bond']),
        'salt_bridges': find_salt_bridges(protein_residues, interaction_params['salt_bridge']),
        'pi_pi': pi_pi, 'pi_cation': pi_cation, 'pi_anion': pi_anion,
        'hydrophobic': find_hydrophobic_interactions(protein_residues, interaction_params['hydrophobic'])
    }
    return all_interactions, has_hydrogens

def write_text_output(file_handle, input_file, has_hydrogens, all_interactions, interaction_params):
    file_handle.write(f"Analysis Report for: {input_file}\n")
    file_handle.write("\n--- Analysis Parameters ---\n")
    for int_type, params in interaction_params.items(): file_handle.write(f"  {int_type.replace('_', ' ').title()}: {', '.join([f'{k}={v}' for k, v in params.items()])}\n")
    file_handle.write("---------------------------\n\n")
    if not has_hydrogens: file_handle.write("WARNING: No hydrogens were detected. H-bond and water bridge analysis will be skipped.\n\n")
    
    interactions_map = { 'Hydrogen Bonds': 'h_bonds', 'Water-Mediated Hydrogen Bridges': 'water_bridges', 'Salt Bridges': 'salt_bridges', 'Pi-Pi Interactions': 'pi_pi', 'Pi-Cation Interactions': 'pi_cation', 'Pi-Anion Interactions': 'pi_anion', 'Hydrophobic Interactions': 'hydrophobic'}
    for title, key in interactions_map.items():
        interactions = all_interactions.get(key, [])
        file_handle.write(f"--- {title} ({len(interactions)}) ---\n")
        if not interactions:
            file_handle.write("\n")
            continue
        for interaction in sorted(interactions, key=lambda x: (x[0].chain_id, x[0].id, x[1].chain_id, x[1].id)):
            r1, r2 = interaction[0], interaction[1]
            if key == 'h_bonds':
                dist, ang, b_type = interaction[2], interaction[3], interaction[4]
                angle_str = f" - Angle: {ang:.2f}°" if ang is not None else ""; file_handle.write(f"{b_type}: {r1.get_resname()}{r1.id} and {r2.get_resname()}{r2.id} - Distance: {dist:.2f} Å{angle_str}\n")
            elif key == 'water_bridges':
                water = interaction[2]; file_handle.write(f"{r1.get_resname()}{r1.id} and {r2.get_resname()}{r2.id} (via {water.get_resname()}{water.id})\n")
            elif key in ['salt_bridges', 'hydrophobic']:
                dist = interaction[2]; file_handle.write(f"{r1.get_resname()}{r1.id} and {r2.get_resname()}{r2.id} - CoM Distance: {dist:.2f} Å\n")
            elif key == 'pi_pi':
                int_type, dist, ang = interaction[2], interaction[3], interaction[4]; file_handle.write(f"{r1.get_resname()}{r1.id} and {r2.get_resname()}{r2.id} - {int_type} - Centroid Dist: {dist:.2f} Å - Angle: {min(ang, 180 - ang):.2f}°\n")
            elif key in ['pi_cation', 'pi_anion']:
                dist, ang = interaction[2], interaction[3]
                angle_str = f" - Angle to Normal: {min(ang, 180-ang):.2f}°" if ang is not None else ""; file_handle.write(f"{r1.get_resname()}{r1.id} and {r2.get_resname()}{r2.id} - Ion-Pi Dist: {dist:.2f} Å{angle_str}\n")
        file_handle.write("\n")

def write_json_output(file_handle, input_file, has_hydrogens, all_interactions, interaction_params):
    output_data = {"source_file": input_file, "parameters": interaction_params, "hydrogens_detected": has_hydrogens, "interactions": []}
    def format_res(res): return {'chain': res.chain_id, 'id': res.id, 'name': res.get_resname()}
    
    # --- BUG FIX: Correctly ordered keys for each interaction type ---
    interaction_configs = {
        'h_bonds': {'type': 'Hydrogen Bond', 'keys': ['res1', 'res2', 'distance', 'angle', 'subtype']},
        'water_bridges': {'type': 'Water Bridge', 'keys': ['res1', 'res2', 'via_water']},
        'salt_bridges': {'type': 'Salt Bridge', 'keys': ['res1', 'res2', 'distance']},
        'pi_pi': {'type': 'Pi-Pi', 'keys': ['res1', 'res2', 'subtype', 'distance', 'angle']},
        'pi_cation': {'type': 'Pi-Cation', 'keys': ['res1', 'res2', 'distance', 'angle']},
        'pi_anion': {'type': 'Pi-Anion', 'keys': ['res1', 'res2', 'distance', 'angle']},
        'hydrophobic': {'type': 'Hydrophobic', 'keys': ['res1', 'res2', 'distance']}
    }
    for int_key, config in interaction_configs.items():
        for interaction in all_interactions.get(int_key, []):
            entry = {'type': config['type']}
            for i, key_name in enumerate(config['keys']):
                val = interaction[i]
                if key_name == 'subtype': entry[key_name] = val
                elif key_name in ['res1', 'res2', 'via_water']: entry[key_name] = format_res(val)
                elif 'angle' in key_name: entry[key_name] = round(min(val, 180 - val), 2) if val is not None else None
                elif isinstance(val, (float, np.floating)): entry[key_name] = round(val, 2)
            output_data['interactions'].append(entry)
            
    json.dump(output_data, file_handle, indent=2)

def generate_chimerax_script(cxc_file, pdb_file, all_interactions):
    colors = {'h_bonds': 'deep sky blue', 'water_bridges': 'dodger blue', 'salt_bridges': 'red', 'pi_pi': 'lime green','pi_cation': 'magenta', 'pi_anion': 'cyan', 'hydrophobic': 'orange'}
    with open(cxc_file, 'w') as f:
        f.write(f"# ChimeraX script for {os.path.basename(pdb_file)}\n\nopen {os.path.abspath(pdb_file)}\nbg color white\nhide ~@H\nshow cartoon\ncolor byhet\n\n")
        all_interacting_res = set()
        water_bridges = all_interactions.get('water_bridges', [])
        if water_bridges:
            water_selectors = " or ".join([f":{i[2].id}.{i[2].chain_id}" for i in water_bridges]); f.write(f"show {water_selectors}\nstyle {water_selectors} ball\n\n")
            for interaction in water_bridges: all_interacting_res.add(interaction[0]); all_interacting_res.add(interaction[1])
        for int_type, interactions in all_interactions.items():
            if not interactions or int_type == 'water_bridges': continue
            color, group_name = colors[int_type], int_type.replace('_', ' ')
            f.write(f"group \"{group_name}\"\n")
            for i, interaction in enumerate(interactions):
                res1, res2 = interaction[0], interaction[1]
                anchor1, anchor2 = f":{res1.id}.{res1.chain_id}@CA", f":{res2.id}.{res2.chain_id}@CA"
                if int_type == 'water_bridges':
                    water_anchor = f":{interaction[2].id}.{interaction[2].chain_id}"
                    f.write(f"distance d{i}_{int_type}a {anchor1} {water_anchor} color {color} dashes 10\n")
                    f.write(f"distance d{i}_{int_type}b {water_anchor} {anchor2} color {color} dashes 10\n")
                else: f.write(f"distance d{i}_{int_type} {anchor1} {anchor2} color {color} dashes 10\n")
        f.write("\n")

def process_pdb_file(pdb_file, output_dir, chimerax, interaction_params):
    """Processes a single PDB file and writes the output."""
    base_name = os.path.splitext(os.path.basename(pdb_file))[0]
    txt_output_file = os.path.join(output_dir, f"{base_name}_interactions.txt")
    json_output_file = os.path.join(output_dir, f"{base_name}_interactions.json")

    print(f"Analyzing {pdb_file}...")
    try:
        all_interactions, has_hydrogens = analyze_and_get_data(pdb_file, interaction_params)

        if all_interactions:
            with open(txt_output_file, 'w') as f:
                write_text_output(f, pdb_file, has_hydrogens, all_interactions, interaction_params)
            with open(json_output_file, 'w') as f:
                write_json_output(f, pdb_file, has_hydrogens, all_interactions, interaction_params)
            if chimerax:
                cxc_file = os.path.join(output_dir, f"{base_name}_interactions.cxc")
                generate_chimerax_script(cxc_file, pdb_file, all_interactions)
            print(f"  - Output saved to {output_dir}")
        else:
            print(f"  - No interactions found for {pdb_file}.")

    except Exception as e:
        print(f"\nAn error occurred during analysis of {pdb_file}: {e}")

def run_interaction_analysis(config):
    pdb_dir = config['pdb_directory']
    pdb_prefix = config.get('pdb_prefix', '')
    pdb_suffix = config.get('pdb_suffix', '.pdb')
    output_dir = config['output_file'] # This is now the output directory
    chimerax = config.get('chimerax', False)
    interaction_params = config.get('interaction_params') # Get interaction parameters from config

    os.makedirs(output_dir, exist_ok=True)

    pdb_files = sorted([f for f in os.listdir(pdb_dir) if f.startswith(pdb_prefix) and f.endswith(pdb_suffix)])

    if not pdb_files:
        print(f"No PDB files found in '{pdb_dir}' with prefix '{pdb_prefix}' and suffix '{pdb_suffix}'.")
        return

    print(f"Found {len(pdb_files)} PDB files to analyze.")
    for pdb_file in pdb_files:
        full_pdb_path = os.path.join(pdb_dir, pdb_file)
        process_pdb_file(full_pdb_path, output_dir, chimerax, interaction_params)

