#!/usr/bin/env python3

import argparse
import os
import subprocess
import shutil
import sys
from typing import Dict, Optional, List
from multiprocessing import Pool, cpu_count

def check_dependencies(dependencies: List[str], verbose: bool = True) -> None:
    """Checks if all required command-line tools are available in the system's PATH."""
    if verbose: print("Checking for required dependencies...")
    for dep in dependencies:
        if not shutil.which(dep):
            raise FileNotFoundError(
                f"Dependency '{dep}' not found. Please ensure it is installed "
                "and accessible in your system's PATH."
            )
    if verbose: print("All dependencies found.")

def clean_single_pdb(args_tuple) -> Dict[str, Optional[str]]:
    """Cleans and standardizes a single PDB file."""
    input_pdb_path, output_pdb_path, remove_chain_id = args_tuple
    pdb_filename = os.path.basename(input_pdb_path)
    try:
        # These are the command-line tools used in the original script.
        cmd1 = ['convpdb.pl', input_pdb_path, '-out', 'genericnoh']
        cmd2 = ['sed', 's/CYH/CYS/g']
        cmd3 = ['grep', '-e', 'ATOM', '-e', 'HETATM']

        # Create a pipeline of subprocesses
        p1 = subprocess.Popen(cmd1, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        p2 = subprocess.Popen(cmd2, stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if p1.stdout: p1.stdout.close()  # Allow p1 to receive a SIGPIPE if p2 exits.
        p3 = subprocess.Popen(cmd3, stdin=p2.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if p2.stdout: p2.stdout.close()

        final_output, p3_stderr = p3.communicate()
        p1_stderr = p1.stderr.read() if p1.stderr else ""
        p2_stderr = p2.stderr.read() if p2.stderr else ""

        if p1.wait() != 0 or p2.wait() != 0 or p3.wait() != 0:
            full_stderr = (f"convpdb.pl error: {p1_stderr.strip()}\n" if p1_stderr else "") + \
                          (f"sed error: {p2_stderr.strip()}\n" if p2_stderr else "") + \
                          (f"grep error: {p3_stderr.strip()}" if p3_stderr else "")
            return {"status": "error", "file": pdb_filename, "message": full_stderr.strip() or 'Unknown pipeline error.'}

        # Process the output to remove chain ID if requested
        content_to_write = final_output
        if remove_chain_id:
            lines = [line[:21] + ' ' + line[22:] if (line.startswith("ATOM  ") or line.startswith("HETATM")) and len(line) > 21 else line for line in final_output.splitlines()]
            content_to_write = "\n".join(lines)
            if final_output and final_output.endswith('\n'):
                content_to_write += '\n'

        with open(output_pdb_path, 'w') as f_out:
            f_out.write(content_to_write)

    except Exception as e:
        return {"status": "error", "file": pdb_filename, "message": f"An unexpected Python error occurred: {e}"}

    return {"status": "success", "file": pdb_filename, "output_path": os.path.abspath(output_pdb_path)}

def run_batch_cleaning(input_dir: str, output_dir: str, root_name: str = "", remove_chain_id: bool = True, jobs: int = cpu_count()):
    """
    Processes a directory of PDB files to clean them in parallel.
    This function is designed to be called from the main workflow script.
    """
    try:
        check_dependencies(["convpdb.pl", "sed", "grep"], verbose=False)
        os.makedirs(output_dir, exist_ok=True)

        files_to_process = [f for f in os.listdir(input_dir) if f.startswith(root_name) and f.endswith('.pdb')]
        
        if not files_to_process:
            print(f"No matching PDB files found in '{input_dir}' with root name '{root_name}'. Skipping cleaning.")
            return

        print(f"Found {len(files_to_process)} PDB files to clean. Output will be in '{output_dir}'.")
        
        tasks = []
        for pdb_filename in sorted(files_to_process):
            input_path = os.path.join(input_dir, pdb_filename)
            output_path = os.path.join(output_dir, f"{os.path.splitext(pdb_filename)[0]}_cleaned.pdb")
            tasks.append((input_path, output_path, remove_chain_id))

        with Pool(processes=jobs) as pool:
            results = pool.map(clean_single_pdb, tasks)

        success_count = sum(1 for r in results if r['status'] == 'success')
        error_files = [r for r in results if r['status'] == 'error']

        print(f"\n--- Cleaning Summary ---")
        print(f"Successfully cleaned {success_count} out of {len(tasks)} files.")
        if error_files:
            print(f"Failed to clean {len(error_files)} file(s):")
            for f in error_files:
                print(f"  - {f['file']}: {f['message']}")
            raise RuntimeError(f"{len(error_files)} file(s) failed to clean.")

    except Exception as e:
        raise e

def main_cli():
    """Handles command-line execution."""
    parser = argparse.ArgumentParser(description="Cleans all PDB files in a directory.")
    parser.add_argument("-i", "--input_dir", required=True, help="Path to the directory containing PDB files.")
    parser.add_argument("-o", "--output_dir", required=True, help="Directory to save the cleaned PDB files.")
    parser.add_argument("-r", "--root_name", default="", help="Optional root name to filter PDB files.")
    parser.add_argument("--keep-chain-id", action="store_false", dest="remove_chain_id", help="Flag to prevent removing chain IDs.")
    parser.set_defaults(remove_chain_id=True)
    parser.add_argument("-j", "--jobs", type=int, default=cpu_count(), help="Number of parallel jobs.")
    
    args = parser.parse_args()
    
    try:
        run_batch_cleaning(args.input_dir, args.output_dir, args.root_name, args.remove_chain_id, args.jobs)
        print("\nBatch cleaning complete.")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)

if __name__ == '__main__':
    main_cli()
