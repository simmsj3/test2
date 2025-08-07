# run_cavity_workflow.py
import os
import sys
import shutil
import subprocess
import yaml
import logging
from multiprocessing import Pool, cpu_count
from common_utils import setup_logging, discover_files_and_frames

ANALYSIS_SCRIPT_PATH = os.path.join(os.path.dirname(__file__), "autosite_contact_analyzer.py")

def process_single_pdb(args_tuple):
    """Worker function to process a single PDB file."""
    pdb_file_path, config, run_dir = args_tuple
    pdb_filename = os.path.basename(pdb_file_path)
    base_name = os.path.splitext(pdb_filename)[0]
    work_dir = os.path.join(run_dir, "autosite_work", base_name)
    json_dir = os.path.join(run_dir, "per_frame_json")
    try:
        if os.path.exists(work_dir):
            shutil.rmtree(work_dir)
        os.makedirs(work_dir, exist_ok=True)
        original_pdb_in_workdir = os.path.join(work_dir, pdb_filename)
        pdbqt_file = os.path.join(work_dir, f"{base_name}.pdbqt")
        shutil.copy(pdb_file_path, original_pdb_in_workdir)
        prep_command = [config['pythonsh_executable'], config['prepare_script'], '-r', original_pdb_in_workdir, '-o', pdbqt_file, '-A', 'bonds_hydrogens']
        subprocess.run(prep_command, capture_output=True, text=True, check=True, cwd=work_dir)
        autosite_command = [config['autosite_exec'], '-r', pdbqt_file, '-o', work_dir, '--spacing', '0.5']
        subprocess.run(autosite_command, capture_output=True, text=True, check=True, cwd=work_dir)
        pseudoligand_prefix = f"{base_name}_fp"
        analysis_command = ['python3', ANALYSIS_SCRIPT_PATH, '--receptor', original_pdb_in_workdir, '--prefix', pseudoligand_prefix, '--distance', str(config['contact_distance'])]
        subprocess.run(analysis_command, capture_output=True, text=True, check=True, cwd=work_dir)
        final_json = os.path.join(work_dir, f"{base_name}_cavity_analysis.json")
        if os.path.exists(final_json):
            shutil.copy(final_json, os.path.join(json_dir, os.path.basename(final_json)))
        else:
            raise FileNotFoundError(f"Expected output {os.path.basename(final_json)} not found after analysis.")
        return f"SUCCESS: {pdb_filename}"
    except subprocess.CalledProcessError as e:
        logging.error(f"A command failed for {pdb_filename}.\nCOMMAND: {' '.join(e.cmd)}\nSTDERR:\n{e.stderr}")
        return f"FAILED: Subprocess error on {pdb_filename}"
    except Exception as e:
        logging.error(f"An unexpected error occurred for {pdb_filename}: {e}")
        return f"FAILED: {e}"

def run_cavity_detection(config):
    run_dir = os.path.join(config['output_root_directory'], config['run_prefix'])
    log_dir, json_dir = os.path.join(run_dir, "logs"), os.path.join(run_dir, "per_frame_json")
    os.makedirs(json_dir, exist_ok=True)
    setup_logging(os.path.join(log_dir, "01_cavity_detection.log"))
    
    logging.info("--- Phase 1: Initial Cavity Detection ---")
    logging.info(f"Full output will be generated in: {run_dir}")

    pdb_frame_map = discover_files_and_frames(directory=config['pdb_directory'], prefix=config['pdb_prefix'], suffix=config['pdb_suffix'])
    if not pdb_frame_map:
        logging.error("Pipeline cannot continue without input PDB files.")
        sys.exit(1)
    pdb_files = list(pdb_frame_map.values())
    
    tasks = [(pdb_path, config, run_dir) for pdb_path in sorted(pdb_files)]
    num_jobs = config.get('parallel_jobs', cpu_count())
    logging.info(f"Starting processing with up to {num_jobs} parallel jobs...")
    with Pool(processes=num_jobs) as pool:
        results = pool.map(process_single_pdb, tasks)
    success_count = sum(1 for r in results if "SUCCESS" in r)
    logging.info(f"--- Workflow Summary ---")
    logging.info(f"Successfully processed {success_count} out of {len(tasks)} files.")
    for res in results:
        if "FAILED" in res:
            logging.warning(res)
    logging.info("--- Phase 1 Complete ---")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python 0_run_cavity_workflow.py /path/to/config.yaml")
        sys.exit(1)
    with open(sys.argv[1], 'r') as f:
        config = yaml.safe_load(f)
    run_cavity_detection(config)
