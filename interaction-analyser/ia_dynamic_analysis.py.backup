import os
import json
import sys
import yaml
import logging
from collections import defaultdict

def run_dynamic_interaction_analysis(config):
    input_dir = config['input_directory']
    output_file = config['output_file']
    
    logging.info("--- Starting Dynamic Interaction Analysis ---")
    logging.info(f"Reading interaction data from: {input_dir}")

    if not os.path.exists(input_dir):
        logging.error(f"Input directory not found: {input_dir}. Aborting dynamic analysis.")
        return

    interaction_files = sorted([f for f in os.listdir(input_dir) if f.endswith('_interactions.json')])
    if not interaction_files:
        logging.warning(f"No interaction JSON files found in {input_dir}. Skipping dynamic analysis.")
        return

    # Dictionary to store tracking data for each unique interaction
    # Key: (res1_chain, res1_id, res1_name, res2_chain, res2_id, res2_name, interaction_type)
    # Value: {'first_frame': int, 'last_frame': int, 'frames_present': set}
    tracked_interactions = defaultdict(lambda: {'first_frame': float('inf'), 'last_frame': float('-inf'), 'frames_present': set()})

    for i, filename in enumerate(interaction_files):
        filepath = os.path.join(input_dir, filename)
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Extract frame number from filename (assuming 'fileXXXXX_interactions.json')
            # This needs to be robust to different naming conventions.
            # For now, let's assume a simple numeric frame from the sorted order or filename.
            # A more robust solution would parse the original PDB filename from 'source_file' in JSON.
            
            # Let's try to get the frame number from the original PDB filename stored in the JSON
            source_pdb_filename = os.path.basename(data.get('source_file', filename))
            try:
                # Assuming source_pdb_filename is like 'file00000_cleaned_scwrl.pdb'
                frame_num_str = ''.join(filter(str.isdigit, source_pdb_filename))
                frame_num = int(frame_num_str) if frame_num_str else i # Fallback to index if no number found
            except ValueError:
                frame_num = i # Fallback to index if parsing fails

            for interaction in data['interactions']:
                res1 = interaction['res1']
                res2 = interaction['res2']
                int_type = interaction['type']

                # Create a canonical key for the interaction
                # Ensure consistent ordering of residues for the key
                # Include subtype for Hydrogen Bonds
                interaction_subtype = interaction.get('subtype') if int_type == 'Hydrogen Bond' else None

                if (res1['chain'], res1['id']) < (res2['chain'], res2['id']):
                    key_residues = (res1['chain'], res1['id'], res1['name'], res2['chain'], res2['id'], res2['name'])
                else:
                    key_residues = (res2['chain'], res2['id'], res2['name'], res1['chain'], res1['id'], res1['name'])

                key = key_residues + (int_type, interaction_subtype)
                
                tracked_interactions[key]['first_frame'] = min(tracked_interactions[key]['first_frame'], frame_num)
                tracked_interactions[key]['last_frame'] = max(tracked_interactions[key]['last_frame'], frame_num)
                tracked_interactions[key]['frames_present'].add(frame_num)

        except json.JSONDecodeError:
            logging.error(f"Error decoding JSON from {filepath}. Skipping.")
        except Exception as e:
            logging.error(f"An unexpected error occurred while processing {filepath}: {e}")

    results = []
    for key, data in tracked_interactions.items():
        res1_chain, res1_id, res1_name, res2_chain, res2_id, res2_name, int_type, interaction_subtype = key
        frames_present_list = sorted(list(data['frames_present']))
        
        lifespan = data['last_frame'] - data['first_frame'] + 1
        persistence = len(frames_present_list)
        
        result_entry = {
            'interaction_type': int_type,
            'residue1': {'chain': res1_chain, 'id': res1_id, 'name': res1_name},
            'residue2': {'chain': res2_chain, 'id': res2_id, 'name': res2_name},
            'first_frame': data['first_frame'],
            'last_frame': data['last_frame'],
            'lifespan_frames': lifespan,
            'persistence_frames': persistence,
            'frames_present': frames_present_list
        }
        if interaction_subtype is not None:
            result_entry['subtype'] = interaction_subtype
        results.append(result_entry)
    
    # Sort results for consistent output
    results.sort(key=lambda x: (x['interaction_type'], x['residue1']['chain'], x['residue1']['id'], x['residue2']['chain'], x['residue2']['id']))

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=4)
    
    logging.info(f"Dynamic interaction analysis complete. Results saved to: {output_file}")

if __name__ == "__main__":
    # This block is for standalone testing/execution
    if len(sys.argv) != 2:
        print("Usage: python ia_dynamic_analysis.py /path/to/config.yaml")
        sys.exit(1)
    
    with open(sys.argv[1], 'r') as f:
        config = yaml.safe_load(f)
    
    # Assuming the config structure will be similar to what main.py passes
    # For standalone testing, you might need to manually set these:
    # config['dynamic_interaction_analysis']['input_directory'] = 'path/to/your/interaction_analysis_results'
    # config['dynamic_interaction_analysis']['output_file'] = 'path/to/your/dynamic_analysis_output.json'

    # Extract relevant part of config for this script
    dynamic_config = config.get('dynamic_interaction_analysis', {})
    
    # Ensure necessary paths are set for standalone run
    if 'input_directory' not in dynamic_config and 'output_root_directory' in config and 'run_prefix' in config:
        dynamic_config['input_directory'] = os.path.join(config['output_root_directory'], config['run_prefix'], 'interaction_analysis_results')
    if 'output_file' not in dynamic_config and 'output_root_directory' in config and 'run_prefix' in config:
        dynamic_config['output_file'] = os.path.join(config['output_root_directory'], config['run_prefix'], 'dynamic_interaction_report.json')

    # Basic logging setup for standalone run
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    run_dynamic_interaction_analysis(dynamic_config)
