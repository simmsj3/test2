import json
import numpy as np
from scipy.signal import find_peaks

# --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- #
# ---                         EVENT THRESHOLDS                        --- #
# ---      Adjust these values to make the detection more or less     --- #
# ---      sensitive to different types of events.                    --- #
# --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- #

VOLUME_CHANGE_THRESHOLD_A3 = 1000.0
RESIDUE_TURNOVER_THRESHOLD = 8
RG_STD_DEV_THRESHOLD = 2.0
STABILITY_CHANGE_THRESHOLD = 4.0


def analyze_track(track_id, track_data):
    """
    Analyzes a single cavity track to find significant dynamic events.
    """
    print(f"\n--- Analyzing Track: {track_id} ---")
    
    if len(track_data) < 5:
        print("Track is too short for meaningful analysis.")
        return []

    frames = np.array([d['frame'] for d in track_data])
    volumes = np.array([d['volume_A3'] for d in track_data])
    rgs = np.array([d['radius_of_gyration_A'] for d in track_data])
    residue_sets = [set(d['contacting_residues']) for d in track_data]

    n_added = [0]
    n_removed = [0]
    n_constant = [len(residue_sets[0])]
    
    for i in range(1, len(residue_sets)):
        prev_set = residue_sets[i-1]
        curr_set = residue_sets[i]
        
        added = len(curr_set - prev_set)
        removed = len(prev_set - curr_set)
        constant = len(prev_set.intersection(curr_set))
        
        n_added.append(added)
        n_removed.append(removed)
        n_constant.append(constant)

    n_added = np.array(n_added)
    n_removed = np.array(n_removed)
    n_constant = np.array(n_constant)
    
    detected_events = []
    
    vol_gradient = np.gradient(volumes)
    rg_gradient = np.gradient(rgs)
    rg_grad_std = np.std(rg_gradient)

    for i, frame in enumerate(frames):
        if vol_gradient[i] > VOLUME_CHANGE_THRESHOLD_A3 and n_added[i] > RESIDUE_TURNOVER_THRESHOLD:
            event = {
                "frame": int(frame),  # <-- CHANGED
                "type": "Major Opening Event",
                "reason": f"Volume increased by {vol_gradient[i]:.0f} Å³ and {n_added[i]} residues were added."
            }
            detected_events.append(event)
            
        elif vol_gradient[i] < -VOLUME_CHANGE_THRESHOLD_A3 and n_removed[i] > RESIDUE_TURNOVER_THRESHOLD:
            event = {
                "frame": int(frame),  # <-- CHANGED
                "type": "Major Closing Event",
                "reason": f"Volume decreased by {abs(vol_gradient[i]):.0f} Å³ and {n_removed[i]} residues were removed."
            }
            detected_events.append(event)

        elif abs(rg_gradient[i]) > RG_STD_DEV_THRESHOLD * rg_grad_std and abs(vol_gradient[i]) < (VOLUME_CHANGE_THRESHOLD_A3 / 2):
            change_type = "Elongation/Irregular" if rg_gradient[i] > 0 else "Compaction/Spherical"
            event = {
                "frame": int(frame),  # <-- CHANGED
                "type": f"Shape Change ({change_type})",
                "reason": f"Rg changed rapidly ({rg_gradient[i]:.2f} Å/frame) while volume was stable."
            }
            detected_events.append(event)

    midpoint = len(n_constant) // 2
    mean_first_half = np.mean(n_constant[:midpoint])
    mean_second_half = np.mean(n_constant[midpoint:])
    
    if abs(mean_first_half - mean_second_half) > STABILITY_CHANGE_THRESHOLD:
        change_type = "less stable" if mean_second_half < mean_first_half else "more stable"
        event = {
            "frame": int(frames[midpoint]),  # <-- CHANGED
            "type": "Lining Stability Change",
            "reason": (f"Lining became {change_type}. Avg constant residues changed from "
                       f"{mean_first_half:.1f} to {mean_second_half:.1f} in the second half of the track.")
        }
        detected_events.append(event)

    return detected_events


def main(json_file):
    """
    Main function to load cavity data and run event spotting on all tracks.
    """
    try:
        with open(json_file, 'r') as f:
            all_tracks_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file '{json_file}' was not found.")
        return
    except json.JSONDecodeError:
        print(f"Error: The file '{json_file}' is not a valid JSON file.")
        return

    all_events = {}
    for track_id, track_data in all_tracks_data.items():
        events = analyze_track(track_id, track_data)
        if events:
            sorted_events = sorted(events, key=lambda x: x['frame'])
            all_events[track_id] = sorted_events
            
            for event in sorted_events:
                print(f"  - Event at Frame {event['frame']}: {event['type']}")
                print(f"    Reason: {event['reason']}")
        else:
            print("  No significant events detected with current thresholds.")

    output_filename = "detected_cavity_events.json"
    with open(output_filename, 'w') as f:
        json.dump(all_events, f, indent=4)
    print(f"\nSummary of all events saved to '{output_filename}'")


if __name__ == "__main__":
    stitched_json_filename = "stitched_cavities_analysis.json"
    main(stitched_json_filename)
