import os
import json
import subprocess
import logging
import sys
import glob
import re
from multiprocessing import Pool, cpu_count

def parse_pross_output(pross_output):
    """Parses the text output of PROSS.p3.py into a structured dictionary."""
    pross_data = {}
    chain_id = None

    for line in pross_output.splitlines():
        chain_match = re.search(r'Chain:\s*(\S*)', line)
        if chain_match:
            chain_id = chain_match.group(1).strip()
            if not chain_id: chain_id = 'A' # Default chain ID if blank
            if chain_id not in pross_data: pross_data[chain_id] = []
            continue

        if "SS MS" in line or not line.strip() or not chain_id:
            continue

        cols = line.split()
        if len(cols) >= 4 and cols[0].isdigit():
            try:
                pross_data[chain_id].append({
                    "residue_number": int(cols[0]),
                    "residue_name": cols[1],
                    "secondary_structure": cols[2],
                    "mesostate": cols[3]
                })
            except (ValueError, IndexError):
                logging.warning(f"Could not parse line in PROSS output: {line}")
                continue
    return pross_data

def _process_single_pdb_for_pross(args_tuple):
    pdb_path, pross_script_path, output_dir = args_tuple
    base_name = os.path.splitext(os.path.basename(pdb_path))[0]
    output_json_path = os.path.join(output_dir, f"{base_name}_ss.json")

    try:
        logging.info(f"Running PROSS on {os.path.basename(pdb_path)}...")
        command = ["python3", pross_script_path, pdb_path]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        pross_data = parse_pross_output(result.stdout)

        if pross_data:
            with open(output_json_path, 'w') as f:
                json.dump(pross_data, f, indent=4)
            logging.info(f"  - Saved secondary structure data to {output_json_path}")
            return f"SUCCESS: {os.path.basename(pdb_path)}"
        else:
            logging.warning(f"No PROSS data parsed for {os.path.basename(pdb_path)}.")
            return f"SKIPPED: No data for {os.path.basename(pdb_path)}"
    except subprocess.CalledProcessError as e:
        logging.error(f"PROSS script failed for {os.path.basename(pdb_path)}.\nSTDERR:\n{e.stderr}")
        return f"FAILED: Subprocess error on {os.path.basename(pdb_path)}"
    except FileNotFoundError:
        logging.error(f"Error: The PROSS script at '{pross_script_path}' was not found.")
        return f"FAILED: PROSS script not found for {os.path.basename(pdb_path)}"
    except Exception as e:
        logging.error(f"An unexpected error occurred for {os.path.basename(pdb_path)}: {e}")
        return f"FAILED: {e}"

def run_secondary_structure_analysis(config):
    """Runs PROSS on all relevant PDB files in the trajectory."""
    pross_executable = config['pross_executable']
    input_dir = os.path.join(config['output_root_directory'], config['scwrl_output_dir_name'])
    output_dir = os.path.join(config['output_root_directory'], config['run_prefix'], config['secondary_structure_analysis_dir_name'])
    pdb_prefix = config['pdb_prefix']
    pdb_suffix = '_cleaned_scwrl.pdb'
    num_jobs = config['secondary_structure_analysis'].get('parallel_jobs', cpu_count())

    os.makedirs(output_dir, exist_ok=True)

    logging.info("--- Starting Secondary Structure Analysis (PROSS) ---")
    logging.info(f"Input PDB directory: {input_dir}")
    logging.info(f"Output directory: {output_dir}")

    pdb_files = sorted(glob.glob(os.path.join(input_dir, f"{pdb_prefix}*{pdb_suffix}")))
    if not pdb_files:
        logging.warning(f"No PDB files found in {input_dir} matching the pattern. Skipping PROSS analysis.")
        return

    tasks = [(pdb_path, pross_executable, output_dir) for pdb_path in pdb_files]

    logging.info(f"Starting secondary structure analysis with {num_jobs} parallel jobs...")
    with Pool(processes=num_jobs) as pool:
        results = pool.map(_process_single_pdb_for_pross, tasks)

    success_count = sum(1 for r in results if "SUCCESS" in r)
    skipped_count = sum(1 for r in results if "SKIPPED" in r)
    logging.info(f"--- Secondary Structure Analysis Summary ---")
    logging.info(f"Successfully processed {success_count} out of {len(tasks)} files.")
    logging.info(f"Skipped {skipped_count} files.")
    for res in results:
        if "FAILED" in res:
            logging.warning(res)

    logging.info("--- Secondary Structure Analysis Complete ---")