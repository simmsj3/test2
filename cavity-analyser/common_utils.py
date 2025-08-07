# common_utils.py
# Contains common utility functions used across the analysis pipeline.

import os
import sys
import logging
import re
import shutil
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

def setup_logging(log_path):
    """Sets up a centralized logger that writes to a file and the console."""
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    # Remove all handlers associated with the root logger object.
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)-8s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_path, mode='w'),
            logging.StreamHandler(sys.stdout)
        ]
    )

def cleanup_previous_outputs(paths_to_delete):
    """
    Safely deletes a list of files and directories.
    This is used to ensure a clean slate for a specific analysis step.
    """
    logging.info("--- Cleaning up previous outputs for this script ---")
    for path in paths_to_delete:
        if os.path.exists(path):
            try:
                if os.path.isfile(path):
                    os.remove(path)
                    logging.info(f"Deleted old file: {os.path.basename(path)}")
                elif os.path.isdir(path):
                    shutil.rmtree(path)
                    logging.info(f"Deleted old directory: {os.path.basename(path)}")
            except OSError as e:
                logging.error(f"Could not delete {path}: {e}")

def discover_files_and_frames(directory, prefix, suffix):
    """
    Discovers files in a directory matching a prefix/suffix pattern
    and extracts the frame number from them.
    """
    frame_map = {}
    logging.info(f"Searching for files in '{directory}' with prefix='{prefix}' and suffix='{suffix}'")
    try:
        for filename in os.listdir(directory):
            if filename.startswith(prefix) and filename.endswith(suffix):
                match = re.search(f'^{re.escape(prefix)}(\\d+){re.escape(suffix)}$', filename)
                if match:
                    frame_num = int(match.group(1))
                    frame_map[frame_num] = os.path.join(directory, filename)
    except FileNotFoundError:
        logging.error(f"Directory not found: {directory}")
        return {}
    if not frame_map:
        logging.warning("No files were found matching the specified pattern.")
    else:
        logging.info(f"Discovered {len(frame_map)} matching files.")
    return frame_map

def parse_pdb_for_resids_and_coords(pdb_file):
    """Parses a PDB file to extract C-alpha atom coordinates and residue IDs."""
    ca_coords, ca_resids = [], []
    try:
        with open(pdb_file, 'r') as f:
            for line in f:
                if line.startswith('ATOM') and line[12:16].strip() == 'CA':
                    ca_coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                    ca_resids.append(int(line[22:26]))
    except Exception as e:
        logging.error(f"Error parsing {pdb_file}: {e}")
        return None, None
    return np.array(ca_resids), np.array(ca_coords)

def jaccard_similarity(set1, set2):
    """Calculates the Jaccard similarity between two sets."""
    if not isinstance(set1, set) or not isinstance(set2, set):
        raise TypeError("Inputs must be sets.")
    if not set1 and not set2: return 1.0
    if not set1 or not set2: return 0.0
    intersection = len(set1.intersection(set2)); union = len(set1.union(set2))
    return intersection / union

def calculate_radius_of_gyration(coords):
    """Calculates the radius of gyration for a set of coordinates."""
    if coords is None or coords.shape[0] == 0: return np.nan
    center_of_mass = np.mean(coords, axis=0)
    return np.sqrt(np.mean(np.sum((coords - center_of_mass)**2, axis=1)))

def calculate_cavity_properties(points):
    """Calculates the convex hull volume and area for a set of points."""
    if points is None or points.shape[0] < 4: return 0.0, 0.0
    try:
        hull = ConvexHull(points); return hull.volume, hull.area
    except Exception as e:
        logging.warning(f"Could not compute convex hull for a cavity: {e}"); return 0.0, 0.0
