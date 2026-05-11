"""
================================================================================
LD2410 Data Organizer - Separate Data by Case (Session)
================================================================================
Author: Yan Lin Htet
Thesis: Microwave-Based Non-Contact Vital Sign Monitoring

Description:
    Reads JSON files with experimental metadata and organizes them into
    Case 1, Case 2, Case 3 based on repeated conditions.
    
    Experimental Design (from thesis):
    - 2 Environments: living_room, hall
    - 3 Distances: 0.5m, 0.8m, 1.0m
    - 2 Postures: sitting, standing
    - 2 Lighting: on, off
    - 2 Participants × 3 Sessions = 144 total files
    
    Each unique condition appears 3 times (once per session).
    This script assigns Case 1, 2, 3 to each repetition.

Usage:
    python ld2410_data_organizer.py --input raw_data/ --output data/
    python ld2410_data_organizer.py --input raw_data/ --output data/ --summary

Output Structure:
    data/
    ├── Case1/
    │   ├── condition_001.json
    │   ├── condition_002.json
    │   └── ...
    ├── Case2/
    │   └── ...
    ├── Case3/
    │   └── ...
    └── summary.csv

================================================================================
"""

import os
import json
import argparse
import csv
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Tuple, Any


def load_json_file(filepath: str) -> Dict:
    """Load a JSON file and return its contents."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARNING] Failed to load {filepath}: {e}")
        return None


def extract_condition_key(data: Dict) -> Tuple:
    """
    Extract condition key from JSON data.
    Returns tuple of (posture, room_type, light, distance) for grouping.
    """
    # Handle different possible key names
    posture = data.get('posture', data.get('Posture', '')).lower().strip()
    room_type = data.get('room_type', data.get('room', data.get('Room', data.get('environment', '')))).lower().strip()
    light = data.get('light', data.get('Light', data.get('lighting', ''))).lower().strip()
    distance = data.get('distance', data.get('Distance', 0))
    
    # Normalize distance to float
    if isinstance(distance, str):
        distance = float(distance.replace('m', '').strip())
    
    # Normalize light values
    if light in ['on', 'true', '1', 'yes']:
        light = 'on'
    elif light in ['off', 'false', '0', 'no']:
        light = 'off'
    
    # Normalize room type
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
    """Create a readable condition ID string."""
    posture, room_type, light, distance = condition
    return f"{posture}_{room_type}_light{light}_{distance}m"


def scan_json_files(input_dir: str) -> List[Dict]:
    """
    Scan input directory for JSON files and load their data.
    Returns list of dicts with filepath and data.
    """
    input_path = Path(input_dir)
    files = []
    
    # Find all JSON files
    json_files = list(input_path.glob('**/*.json'))
    
    print(f"[INFO] Found {len(json_files)} JSON files in {input_dir}")
    
    for filepath in sorted(json_files):
        data = load_json_file(filepath)
        if data:
            files.append({
                'filepath': str(filepath),
                'filename': filepath.name,
                'data': data
            })
    
    return files


def organize_by_condition(files: List[Dict]) -> Dict[Tuple, List[Dict]]:
    """
    Group files by experimental condition.
    Returns dict mapping condition tuple to list of files.
    """
    conditions = defaultdict(list)
    
    for file_info in files:
        data = file_info['data']
        condition_key = extract_condition_key(data)
        conditions[condition_key].append(file_info)
    
    return conditions


def assign_cases(conditions: Dict[Tuple, List[Dict]]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Assign Case 1, 2, 3 to each file based on condition repetition.
    
    For each condition, the first occurrence = Case 1,
    second = Case 2, third = Case 3.
    """
    case1_files = []
    case2_files = []
    case3_files = []
    
    for condition, file_list in conditions.items():
        # Sort by filename or timestamp to ensure consistent ordering
        sorted_files = sorted(file_list, key=lambda x: x['filename'])
        
        condition_id = create_condition_id(condition)
        
        for i, file_info in enumerate(sorted_files):
            # Add condition info to data
            file_info['data']['condition_id'] = condition_id
            file_info['data']['condition'] = {
                'posture': condition[0],
                'room_type': condition[1],
                'light': condition[2],
                'distance': condition[3]
            }
            
            if i == 0:
                file_info['case'] = 1
                case1_files.append(file_info)
            elif i == 1:
                file_info['case'] = 2
                case2_files.append(file_info)
            elif i == 2:
                file_info['case'] = 3
                case3_files.append(file_info)
            else:
                # More than 3 repetitions - assign to case based on modulo
                case_num = (i % 3) + 1
                file_info['case'] = case_num
                if case_num == 1:
                    case1_files.append(file_info)
                elif case_num == 2:
                    case2_files.append(file_info)
                else:
                    case3_files.append(file_info)
                print(f"[WARNING] Condition {condition_id} has >3 files, assigning to Case {case_num}")
    
    return case1_files, case2_files, case3_files


def save_case_files(case_files: List[Dict], output_dir: Path, case_num: int):
    """Save files for a specific case to output directory."""
    case_dir = output_dir / f"Case{case_num}"
    case_dir.mkdir(parents=True, exist_ok=True)
    
    saved_count = 0
    
    for i, file_info in enumerate(sorted(case_files, key=lambda x: x['data'].get('condition_id', ''))):
        data = file_info['data']
        condition_id = data.get('condition_id', f'unknown_{i}')
        
        # Create filename
        filename = f"{condition_id}_case{case_num}.json"
        output_path = case_dir / filename
        
        # Add case number to data
        data['case_number'] = case_num
        data['original_file'] = file_info['filename']
        
        # Save JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        saved_count += 1
    
    print(f"[OK] Case {case_num}: Saved {saved_count} files to {case_dir}")
    return saved_count


def generate_summary(case1: List, case2: List, case3: List, output_dir: Path):
    """Generate summary CSV file with all conditions and cases."""
    summary_path = output_dir / "summary.csv"
    
    all_files = []
    for f in case1:
        f['assigned_case'] = 1
        all_files.append(f)
    for f in case2:
        f['assigned_case'] = 2
        all_files.append(f)
    for f in case3:
        f['assigned_case'] = 3
        all_files.append(f)
    
    with open(summary_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'original_filename', 'case', 'condition_id',
            'posture', 'room_type', 'light', 'distance',
            'respiration_rate_bpm', 'participant', 'session'
        ])
        
        for file_info in sorted(all_files, key=lambda x: (x['assigned_case'], x['data'].get('condition_id', ''))):
            data = file_info['data']
            condition = data.get('condition', {})
            
            writer.writerow([
                file_info['filename'],
                file_info['assigned_case'],
                data.get('condition_id', ''),
                condition.get('posture', data.get('posture', '')),
                condition.get('room_type', data.get('room_type', '')),
                condition.get('light', data.get('light', '')),
                condition.get('distance', data.get('distance', '')),
                data.get('respiration_rate', data.get('bpm', data.get('respiration_rate_bpm', ''))),
                data.get('participant', data.get('subject', '')),
                data.get('session', '')
            ])
    
    print(f"[OK] Summary saved: {summary_path}")


def print_statistics(conditions: Dict, case1: List, case2: List, case3: List):
    """Print statistics about the organized data."""
    print("\n" + "=" * 60)
    print("DATA ORGANIZATION SUMMARY")
    print("=" * 60)
    
    print(f"\nTotal unique conditions: {len(conditions)}")
    print(f"Expected conditions: 24 (2 rooms × 3 distances × 2 postures × 2 lights)")
    
    print(f"\nFiles per case:")
    print(f"  Case 1: {len(case1)} files")
    print(f"  Case 2: {len(case2)} files")
    print(f"  Case 3: {len(case3)} files")
    print(f"  Total:  {len(case1) + len(case2) + len(case3)} files")
    
    # Check for conditions with wrong number of repetitions
    print(f"\nCondition repetition check:")
    issues = []
    for condition, files in conditions.items():
        if len(files) != 3:
            issues.append((create_condition_id(condition), len(files)))
    
    if issues:
        print("  [WARNING] Conditions with != 3 repetitions:")
        for cond_id, count in issues:
            print(f"    - {cond_id}: {count} files")
    else:
        print("  [OK] All conditions have exactly 3 repetitions")
    
    # List all conditions
    print(f"\nAll conditions found:")
    for i, condition in enumerate(sorted(conditions.keys()), 1):
        cond_id = create_condition_id(condition)
        count = len(conditions[condition])
        print(f"  {i:2d}. {cond_id} ({count} files)")
    
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Organize LD2410 experimental data into Case 1, 2, 3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python ld2410_data_organizer.py --input raw_data/ --output data/
    python ld2410_data_organizer.py --input collected/ --output organized/ --summary
    
Expected JSON structure:
    {
        "posture": "sitting" or "standing",
        "room_type": "living_room" or "hall",
        "light": "on" or "off",
        "distance": 0.5 or 0.8 or 1.0,
        "respiration_rate": 14.5,
        "participant": "P1",
        "session": 1,
        ...signal data...
    }
        """
    )
    
    parser.add_argument("--input", "-i", type=str, required=True,
                       help="Input directory containing JSON files")
    parser.add_argument("--output", "-o", type=str, default="data",
                       help="Output directory (default: data/)")
    parser.add_argument("--summary", "-s", action="store_true",
                       help="Generate summary CSV file")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Print detailed information")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("LD2410 Data Organizer")
    print("Separate experimental data into Case 1, 2, 3")
    print("=" * 60 + "\n")
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    
    # Validate input
    if not input_dir.exists():
        print(f"[ERROR] Input directory not found: {input_dir}")
        return 1
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Scan and load JSON files
    print("[STEP 1] Scanning JSON files...")
    files = scan_json_files(args.input)
    
    if not files:
        print("[ERROR] No valid JSON files found!")
        return 1
    
    # Step 2: Organize by condition
    print("\n[STEP 2] Organizing by condition...")
    conditions = organize_by_condition(files)
    print(f"[OK] Found {len(conditions)} unique conditions")
    
    # Step 3: Assign cases
    print("\n[STEP 3] Assigning Case 1, 2, 3...")
    case1, case2, case3 = assign_cases(conditions)
    
    # Step 4: Save files
    print("\n[STEP 4] Saving organized files...")
    save_case_files(case1, output_dir, 1)
    save_case_files(case2, output_dir, 2)
    save_case_files(case3, output_dir, 3)
    
    # Step 5: Generate summary
    if args.summary:
        print("\n[STEP 5] Generating summary...")
        generate_summary(case1, case2, case3, output_dir)
    
    # Print statistics
    print_statistics(conditions, case1, case2, case3)
    
    print(f"\n[DONE] Output saved to: {output_dir}")
    print(f"  - {output_dir}/Case1/  ({len(case1)} files)")
    print(f"  - {output_dir}/Case2/  ({len(case2)} files)")
    print(f"  - {output_dir}/Case3/  ({len(case3)} files)")
    
    return 0


if __name__ == "__main__":
    exit(main())
