import os
import subprocess
import shutil
import logging
import json
import tempfile
from multiprocessing import Pool, cpu_count

def parse_dielectric_file(file_path):
    if not file_path or not os.path.exists(file_path):
        return None
    data = {}
    with open(file_path, 'r') as f:
        for line in f:
            cols = line.split()
            if len(cols) >= 3 and cols[0].isdigit():
                data[cols[0]] = {'amino_acid': cols[1], 'dielectric_value': float(cols[2])}
    return data

def _process_single_pdb_for_dielectric(args_tuple):
    """Worker function to process a single PDB file for dielectric analysis."""
    pdb_file_path, config, output_directory = args_tuple
    pdb_filename = os.path.basename(pdb_file_path)
    base_name = os.path.splitext(pdb_filename)[0]

    # Create a temporary PDB file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdb") as tmp_pdb_file:
        shutil.copy(pdb_file_path, tmp_pdb_file.name)
        temp_pdb_path = tmp_pdb_file.name

    # Create a temporary file for protDielectric output
    with tempfile.NamedTemporaryFile(delete=False, suffix=".out") as tmp_output_file:
        temp_output_path = tmp_output_file.name

    try:
        # Run protDielectric on the temporary PDB file and redirect stdout to temp_output_path
        command = [config['prot_dielectric_executable'], temp_pdb_path]
        logging.info(f"Running command for {pdb_filename}: {' '.join(command)} > {temp_output_path}")
        
        with open(temp_output_path, 'w') as outfile:
            result = subprocess.run(command, stdout=outfile, stderr=subprocess.PIPE, text=True, check=True)
        
        # Replace newlines in stderr before logging to avoid SyntaxError
        stderr_cleaned = result.stderr.replace("\n", "\\n")

        if result.stderr:
            logging.warning(f"protDielectric stderr for {pdb_filename}:\n{stderr_cleaned}")

        if os.path.exists(temp_output_path):
            dielectric_data = parse_dielectric_file(temp_output_path)
            if dielectric_data:
                output_json_path = os.path.join(output_directory, f"{base_name}_dielectric.json")
                with open(output_json_path, 'w') as f:
                    json.dump(dielectric_data, f, indent=4)
                logging.info(f"Saved dielectric data for {pdb_filename} to {output_json_path}")
                return f"SUCCESS: {pdb_filename}"
            else:
                logging.warning(f"No dielectric data parsed from {temp_output_path} for {pdb_filename}")
                return f"FAILED: No data parsed for {pdb_filename}"
        else:
            logging.error(f"protDielectric output file {temp_output_path} not found for {pdb_filename}")
            return f"FAILED: Output file not found for {pdb_filename}"

    except subprocess.CalledProcessError as e:
        logging.error(f"A command failed for {pdb_filename}.\nCOMMAND: {' '.join(e.cmd)}\nSTDERR:\n{e.stderr}")
        return f"FAILED: Subprocess error on {pdb_filename}"
    except Exception as e:
        logging.error(f"An unexpected error occurred for {pdb_filename}: {e}")
        return f"FAILED: {e}"
    finally:
        # Clean up temporary files
        if os.path.exists(temp_pdb_path):
            os.remove(temp_pdb_path)
        if os.path.exists(temp_output_path):
            os.remove(temp_output_path)
        logging.info(f"Cleaned up temporary files for {pdb_filename}")

def run_dielectric_analysis(config):
    logging.info("Starting dielectric analysis...")

    pdb_input_directory = config['pdb_input_directory']
    output_directory = config['dielectric_analysis_output_dir']
    pdb_prefix = config['pdb_prefix']
    pdb_suffix = config['pdb_suffix']
    num_jobs = config['dielectric_analysis'].get('parallel_jobs', cpu_count())

    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    pdb_files = []
    for filename in os.listdir(pdb_input_directory):
        if filename.startswith(pdb_prefix) and filename.endswith(pdb_suffix):
            pdb_files.append(os.path.join(pdb_input_directory, filename))
    
    if not pdb_files:
        logging.warning(f"No PDB files found matching {pdb_prefix}*{pdb_suffix} in {pdb_input_directory}. Skipping dielectric analysis.")
        return

    tasks = [(pdb_file_path, config, output_directory) for pdb_file_path in sorted(pdb_files)]

    logging.info(f"Starting dielectric analysis with {num_jobs} parallel jobs...")
    with Pool(processes=num_jobs) as pool:
        results = pool.map(_process_single_pdb_for_dielectric, tasks)

    success_count = sum(1 for r in results if "SUCCESS" in r)
    logging.info(f"--- Dielectric Analysis Summary ---")
    logging.info(f"Successfully processed {success_count} out of {len(tasks)} files.")
    for res in results:
        if "FAILED" in res:
            logging.warning(res)
    logging.info("Dielectric analysis complete.")