import os
import json
from pathlib import Path
from tqdm import tqdm

def normalize_json_image_path(json_path: str, data_dir_name: str) -> str:
    """
    Normalizes the image path found in the JSONL file.
    
    This function handles the case where the path stored in the JSONL is
    absolute-like (e.g., "synthetic_diagrams_large/images/chart.png")
    and converts it to the expected relative format (e.g., "images/chart.png").
    """
    # Ensure consistent path separators (forward slashes)
    json_path = json_path.replace(os.path.sep, '/')
    
    # Split the path into components
    path_parts = json_path.split('/')
    
    # Find the 'images' directory and take everything after it
    if 'images' in path_parts:
        images_index = path_parts.index('images')
        # Re-join from 'images' onward
        normalized_path = "/".join(path_parts[images_index:])
        return normalized_path
        
    # Fallback: if 'images' isn't in the path, it might be a malformed entry
    # or just the filename. We'll prepend 'images/'
    if not json_path.startswith('images/'):
        return f"images/{Path(json_path).name}"
        
    return json_path

def clean_dataset_directory(data_dir_name: str):
    """
    Checks the integrity of a dataset directory.
    
    1. Finds all images in the /images subfolder.
    2. Finds all image paths listed in the dataset.jsonl.
    3. Normalizes the JSONL paths to match the disk paths.
    4. Reports on orphans (images without metadata, metadata without images).
    5. Writes a new 'dataset.cleaned.jsonl' containing only valid, matching records
       with the *corrected* relative paths.
    """
    
    # --- 1. Configuration ---
    DATA_DIR = Path(data_dir_name)
    IMAGES_DIR = DATA_DIR / "images"
    METADATA_PATH = DATA_DIR / "dataset.jsonl"
    CLEANED_METADATA_PATH = DATA_DIR / "dataset.cleaned.jsonl"

    if not DATA_DIR.exists() or not IMAGES_DIR.exists() or not METADATA_PATH.exists():
        print(f"Error: Directory '{DATA_DIR}' or its contents not found.")
        print(f"Please ensure '{data_dir_name}' exists with 'images' and 'dataset.jsonl'.")
        return

    print(f"--- Starting Integrity Check for: {DATA_DIR} ---")

    # --- 2. Get all image paths from the disk (images folder) ---
    print(f"Scanning images in {IMAGES_DIR}...")
    
    # We get paths relative to DATA_DIR (e.g., "images/chart_123.png")
    disk_image_paths = set()
    for img_file in IMAGES_DIR.glob("*.png"): # Assuming .png, add more if needed
        relative_path_str = str(img_file.relative_to(DATA_DIR)).replace(os.path.sep, '/')
        disk_image_paths.add(relative_path_str)

    print(f"Found {len(disk_image_paths)} .png files on disk.")

    # --- 3. Get all image paths from the metadata (JSONL) ---
    print(f"Reading metadata from {METADATA_PATH}...")
    metadata_image_paths = set() # Stores the *normalized* paths
    original_metadata_map = {} # Stores {normalized_path: original_record}
    total_lines = 0
    corrupt_lines = 0
    
    try:
        with open(METADATA_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                total_lines += 1
                try:
                    record = json.loads(line)
                    json_path = record.get('image_path')
                    
                    if json_path:
                        # This is the crucial fix
                        normalized_path = normalize_json_image_path(json_path, data_dir_name)
                        
                        metadata_image_paths.add(normalized_path)
                        # Store the original record, we'll fix its path on write
                        original_metadata_map[normalized_path] = record
                        
                except json.JSONDecodeError:
                    corrupt_lines += 1
    except FileNotFoundError:
        print(f"Error: Metadata file not found at {METADATA_PATH}")
        return

    print(f"Found {len(metadata_image_paths)} unique image paths in {total_lines} metadata records.")
    if corrupt_lines > 0:
        print(f"Warning: Skipped {corrupt_lines} corrupted JSON lines.")

    # --- 4. Find and Report Discrepancies ---
    orphan_metadata_entries = metadata_image_paths - disk_image_paths
    orphan_image_files = disk_image_paths - metadata_image_paths
    valid_entries = metadata_image_paths.intersection(disk_image_paths)

    print("\n--- Integrity Report ---")
    print(f"  Valid, matching entries: {len(valid_entries)}")
    print(f"  Orphan metadata (in JSONL, no file): {len(orphan_metadata_entries)}")
    print(f"  Orphan image files (on disk, no JSONL): {len(orphan_image_files)}")

    if orphan_metadata_entries:
        print("\n[PROBLEM] Found metadata for images that don't exist. This is what causes training errors.")
        # Print one example
        if orphan_metadata_entries:
            example_orphan = next(iter(orphan_metadata_entries))
            print(f"  Example orphan metadata entry: '{example_orphan}'")
    else:
        print("\n[INFO] Dataset looks clean! No orphan metadata found.")

    if orphan_image_files:
        print("[INFO] Found image files on disk that are not in the metadata. These waste space.")
        if orphan_image_files:
            print("  Example orphan image file:", next(iter(orphan_image_files)))

    # --- 5. Create the new, cleaned JSONL file ---
    print(f"\nWriting clean metadata to {CLEANED_METADATA_PATH}...")
    
    cleaned_records_count = 0
    
    # We iterate over the *valid* paths we found
    with open(CLEANED_METADATA_PATH, 'w', encoding='utf-8') as outfile:
        for valid_path in tqdm(valid_entries, desc="Writing clean metadata"):
            # Get the original record
            if valid_path in original_metadata_map:
                record = original_metadata_map[valid_path]
                
                # *** THIS IS THE FIX ***
                # Overwrite the old, bad path with the correct relative path
                record['image_path'] = valid_path 
                
                outfile.write(json.dumps(record) + '\n')
                cleaned_records_count += 1
            
    print("\n--- Cleaning Complete ---")
    print(f"  Original records read: {total_lines}")
    print(f"  Clean records written: {cleaned_records_count}")
    print(f"  Records removed (missing images): {len(orphan_metadata_entries)}")
    
    print(f"\nAction Required:")
    print(f"1. A new file '{CLEANED_METADATA_PATH}' has been created.")
    print(f"   This file contains the *corrected* relative image paths.")
    print(f"2. To fix your training, you can:")
    print(f"   a) Rename '{METADATA_PATH}' to 'dataset.jsonl.bak'")
    print(f"   b) Rename '{CLEANED_METADATA_PATH}' to 'dataset.jsonl'")
    print(f"3. After that, your train script should run without 'FileNotFound' errors.")

if __name__ == "__main__":
    # Run the cleaning process on the specified directory
    clean_dataset_directory("synthetic_diagrams_large")
    
    # You can also run it on the huggingface one if needed
    # print("\n")
    # clean_dataset_directory("huggingface_diagrams")