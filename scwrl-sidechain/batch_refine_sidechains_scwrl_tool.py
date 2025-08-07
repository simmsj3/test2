#!/usr/bin/env python3

import argparse
import os
import subprocess
import sys
from multiprocessing import Pool, cpu_count

def run_scwrl_on_single_file(args_tuple):
    """Worker function for multiprocessing to run SCWRL on one PDB file."""
    input_pdb_path, output_pdb_path, scwrl_executable_path = args_tuple
    try:
        if os.path.exists(output_pdb_path):
            os.remove(output_pdb_path)
        
        scwrl_cmd = [scwrl_executable_path, '-i', input_pdb_path, '-o', output_pdb_path, '-h']
        result = subprocess.run(scwrl_cmd, capture_output=True, text=True, check=False)

        if result.returncode != 0:
            error_msg = result.stderr.strip() if result.stderr else "SCWRL4 failed with no error message."
            return {"status": "error", "file": os.path.basename(input_pdb_path), "reason": error_msg}
        
        return {"status": "success", "file": os.path.basename(input_pdb_path)}

    except Exception as e:
        return {"status": "error", "file": os.path.basename(input_pdb_path), "reason": str(e)}

def run_batch_scwrl(input_dir: str, output_dir: str, scwrl_exec: str, prefix: str = "", suffix: str = "_cleaned.pdb", jobs: int = cpu_count()):
    """
    Processes a directory of PDB files in parallel using SCWRL4.
    Designed to be called from the main workflow script.
    """
    if not os.path.isfile(scwrl_exec) or not os.access(scwrl_exec, os.X_OK):
        raise FileNotFoundError(f"Scwrl4 executable not found or not executable at: {scwrl_exec}")

    os.makedirs(output_dir, exist_ok=True)

    files_to_process = [f for f in os.listdir(input_dir) if f.startswith(prefix) and f.endswith(suffix)]
    
    if not files_to_process:
        print(f"No matching files found in '{input_dir}' with prefix='{prefix}' and suffix='{suffix}'.")
        return

    print(f"Found {len(files_to_process)} PDB files to process with SCWRL. Output will be in '{output_dir}'.")

    tasks = []
    for pdb_filename in files_to_process:
        input_path = os.path.join(input_dir, pdb_filename)
        output_filename = f"{os.path.splitext(pdb_filename)[0]}_scwrl.pdb"
        output_path = os.path.join(output_dir, output_filename)
        tasks.append((input_path, output_path, scwrl_exec))

    with Pool(processes=jobs) as pool:
        results = pool.map(run_scwrl_on_single_file, tasks)

    failed_files = [r for r in results if r['status'] == 'error']
    if failed_files:
        error_message = "SCWRL4 failed for the following files:\n"
        for f in failed_files:
            error_message += f"  - {f['file']}: {f['reason']}\n"
        raise RuntimeError(error_message)

def main_cli():
    """Handles command-line execution."""
    parser = argparse.ArgumentParser(description="Refines sidechains for a batch of PDB files using SCWRL4.")
    parser.add_argument("-i", "--input_dir", required=True, help="Directory of PDB files.")
    parser.add_argument("-o", "--output_dir", required=True, help="Directory to save refined PDBs.")
    parser.add_argument("--scwrl_exec", required=True, help="Full path to the Scwrl4 executable.")
    parser.add_argument("--prefix", default="", help="Optional prefix of filenames to process.")
    parser.add_argument("--suffix", default="_cleaned.pdb", help="Optional suffix of filenames to process.")
    parser.add_argument("-j", "--jobs", type=int, default=cpu_count(), help="Number of parallel jobs.")
    args = parser.parse_args()

    try:
        run_batch_scwrl(args.input_dir, args.output_dir, args.scwrl_exec, args.prefix, args.suffix, args.jobs)
        print("\nSCWRL batch processing complete.")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)

if __name__ == '__main__':
    main_cli()