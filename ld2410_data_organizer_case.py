"""
================================================================================
LD2410 Data Organizer - Combine Data into Case 1, 2, 3 JSON Files
================================================================================
Author: Yan Lin Htet
Thesis: Microwave-Based Non-Contact Vital Sign Monitoring

Description:
    Reads 144 JSON files and organizes them into 3 single JSON files:
    - Case1.json (all conditions from session 1)
    - Case2.json (all conditions from session 2)
    - Case3.json (all conditions from session 3)
    
    Experimental Design:
    - 2 Rooms × 3 Distances × 2 Postures × 2 Lights = 24 conditions
    - 3 Sessions per condition = 72 files per participant
    - 2 Participants = 144 total files
    
    Each condition repeated 3 times → assigned to Case 1, 2, 3

Usage:
    python ld2410_data_organizer.py --input raw_data/ --output data/

Output:
    data/
    ├── Case1.json   (48 records in one file)
    ├── Case2.json   (48 records in one file)
    └── Case3.json   (48 records in one file)

================================================================================
"""

import os
import json
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Tuple, Any


def load_json_file(filepath: str) -> Dict:
    """Load a JSON file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARNING] Failed to load {filepath}: {e}")
        return None


def extract_condition_key(data: Dict) -> Tuple:
    """
    Extract condition key from JSON data.
    Returns tuple: (posture, room_type, light, distance)
    """
    # Get values (handle different key names)
    posture = str(data.get('posture', data.get('Posture', ''))).lower().strip()
    room_type = str(data.get('room_type', data.get('room', data.get('Room', data.get('environment', ''))))).lower().strip()
    light = str(data.get('light', data.get('Light', data.get('lighting', '')))).lower().strip()
    distance = data.get('distance', data.get('Distance', 0))
    
    # Normalize distance
    if isinstance(distance, str):
        distance = float(distance.replace('m', '').strip())
    
    # Normalize light
    if light in ['on', 'true', '1', 'yes']:
        light = 'on'
    elif light in ['off', 'false', '0', 'no']:
        light = 'off'
    
    # Normalize room
    if 'living' in room_type:
        room_type = 'living_room'
    elif 'hall' in room_type:
        room_type = 'hall'
    
    # Normalize posture
    if 'sit' in posture:
        posture = 'sitting'
    elif 'stand' in posture:
        posture = 'standing'
    
    return (posture, room_type, light, distance)


def create_condition_id(condition: Tuple) -> str:
    """Create readable condition ID."""
    posture, room_type, light, distance = condition
    return f"{posture}_{room_type}_light{light}_{distance}m"


def scan_json_files(input_dir: str) -> List[Dict]:
    """Scan and load all JSON files."""
    input_path = Path(input_dir)
    files = []
    
    json_files = list(input_path.glob('**/*.json'))
    print(f"[INFO] Found {len(json_files)} JSON files")
    
    for filepath in sorted(json_files):
        data = load_json_file(filepath)
        if data:
            files.append({
                'filepath': str(filepath),
                'filename': filepath.name,
                'data': data
            })
    
    return files


def organize_into_cases(files: List[Dict]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Organize files into Case 1, 2, 3 based on condition repetition.
    
    Returns:
        (case1_records, case2_records, case3_records)
    """
    # Group by condition
    conditions = defaultdict(list)
    
    for file_info in files:
        data = file_info['data']
        condition_key = extract_condition_key(data)
        conditions[condition_key].append(file_info)
    
    print(f"[INFO] Found {len(conditions)} unique conditions")
    
    # Assign to cases
    case1_records = []
    case2_records = []
    case3_records = []
    
    for condition_key, file_list in conditions.items():
        # Sort by filename for consistent ordering
        sorted_files = sorted(file_list, key=lambda x: x['filename'])
        condition_id = create_condition_id(condition_key)
        
        for i, file_info in enumerate(sorted_files):
            # Create record with all info
            data = file_info['data'].copy()
            
            # Add condition metadata
            data['condition_id'] = condition_id
            data['posture'] = condition_key[0]
            data['room_type'] = condition_key[1]
            data['light'] = condition_key[2]
            data['distance'] = condition_key[3]
            data['original_file'] = file_info['filename']
            
            # Assign to case
            if i == 0:
                data['case'] = 1
                case1_records.append(data)
            elif i == 1:
                data['case'] = 2
                case2_records.append(data)
            elif i == 2:
                data['case'] = 3
                case3_records.append(data)
            else:
                # More than 3 - use modulo
                case_num = (i % 3) + 1
                data['case'] = case_num
                if case_num == 1:
                    case1_records.append(data)
                elif case_num == 2:
                    case2_records.append(data)
                else:
                    case3_records.append(data)
                print(f"[WARNING] {condition_id} has >3 files")
    
    # Sort each case by condition_id
    case1_records.sort(key=lambda x: x['condition_id'])
    case2_records.sort(key=lambda x: x['condition_id'])
    case3_records.sort(key=lambda x: x['condition_id'])
    
    return case1_records, case2_records, case3_records


def save_case_json(records: List[Dict], output_path: Path):
    """Save case data to single JSON file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"[OK] Saved {len(records)} records to {output_path}")


def print_summary(case1: List, case2: List, case3: List):
    """Print summary of organized data."""
    print("\n" + "=" * 60)
    print("ORGANIZATION SUMMARY")
    print("=" * 60)
    
    print(f"\nRecords per case:")
    print(f"  Case1.json: {len(case1)} records")
    print(f"  Case2.json: {len(case2)} records")
    print(f"  Case3.json: {len(case3)} records")
    print(f"  Total:      {len(case1) + len(case2) + len(case3)} records")
    
    # Show sample conditions
    print(f"\nSample records in Case1.json:")
    for i, record in enumerate(case1[:5], 1):
        bpm = record.get('respiration_rate', record.get('bpm', record.get('respiration_rate_bpm', 'N/A')))
        print(f"  {i}. {record['condition_id']} - BPM: {bpm}")
    if len(case1) > 5:
        print(f"  ... and {len(case1) - 5} more")
    
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Organize 144 JSON files into Case1.json, Case2.json, Case3.json",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python ld2410_data_organizer.py --input raw_data/ --output data/
    
Input JSON should contain:
    - posture: "sitting" or "standing"
    - room_type: "living_room" or "hall"
    - light: "on" or "off"
    - distance: 0.5, 0.8, or 1.0
    - respiration_rate: BPM value
        """
    )
    
    parser.add_argument("--input", "-i", type=str, required=True,
                       help="Input directory with JSON files")
    parser.add_argument("--output", "-o", type=str, default="data",
                       help="Output directory (default: data/)")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("LD2410 Data Organizer")
    print("Combine into Case1.json, Case2.json, Case3.json")
    print("=" * 60 + "\n")
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    
    # Validate input
    if not input_dir.exists():
        print(f"[ERROR] Input directory not found: {input_dir}")
        return 1
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Load files
    print("[STEP 1] Loading JSON files...")
    files = scan_json_files(args.input)
    
    if not files:
        print("[ERROR] No JSON files found!")
        return 1
    
    # Step 2: Organize into cases
    print("\n[STEP 2] Organizing into Case 1, 2, 3...")
    case1, case2, case3 = organize_into_cases(files)
    
    # Step 3: Save JSON files
    print("\n[STEP 3] Saving JSON files...")
    save_case_json(case1, output_dir / "Case1.json")
    save_case_json(case2, output_dir / "Case2.json")
    save_case_json(case3, output_dir / "Case3.json")
    
    # Print summary
    print_summary(case1, case2, case3)
    
    print(f"\n[DONE] Output saved to:")
    print(f"  - {output_dir}/Case1.json")
    print(f"  - {output_dir}/Case2.json")
    print(f"  - {output_dir}/Case3.json")
    
    return 0


if __name__ == "__main__":
    exit(main())
