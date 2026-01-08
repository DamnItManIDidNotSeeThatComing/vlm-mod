import os
import json
import re
from pathlib import Path
from PIL import Image
import datasets
import tqdm  # Changed from "from tqdm import tqdm"
from typing import Dict, Any, Optional, Tuple, List
import io  # Import io for byte streams

# --- Configuration ---

# Define a new output directory to keep downloaded data separate
OUTPUT_DIR = Path("huggingface_diagrams")
IMAGES_DIR = OUTPUT_DIR / "images"
METADATA_PATH = OUTPUT_DIR / "dataset.jsonl"

# Configuration for the datasets to download and process
# We'll map each dataset's unique structure to our unified format.
DATASET_CONFIG = {
    # Simpler version of ChartQA, good structure
    "vikhyatk/chartqa": {
        "splits": ["test"], # This dataset only has a 'test' split
        "trust_remote_code": False
    },
    # The main ChartQA dataset
    "lmms-lab/ChartQA": {
        "config_name": "default", # Added config_name
        "splits": ["train", "test"],
        "trust_remote_code": True # Requires remote code
    },
    # For reasoning/explanation traces
    "derek-thomas/ScienceQA": { # Replaced data-layer/ScienceQA
        "splits": ["train", "validation", "test"],
        "trust_remote_code": False # This version doesn't need remote code
    },
    # For technical diagrams from papers
    "google/spiqa": {
        "config_name": "default",  # Changed from "spiqa" back to "default"
        "splits": ["train", "validation"],
        "trust_remote_code": True
    }
}

# --- Normalization Functions ---

def normalize_vikhyatk_chartqa(item: Dict[str, Any]) -> Tuple[Optional[Image.Image], Optional[Dict[str, Any]]]:
    """
    Normalizes an item from the 'vikhyatk/chartqa' dataset.
    This dataset has QA pairs in a list.
    """
    try:
        image = item['image']
        qa_list = item['qa']
        
        qa_pairs = []
        for qa in qa_list:
            qa_pairs.append({
                "question": qa['question'],
                "answer": qa['answer'],
                "reasoning": None # No reasoning provided
            })
            
        recipe = {
            "plot_type": "chart_general",
            "title": None,
            "data_params": None, # No raw data provided
            "qa_pairs": qa_pairs
        }
        return image, recipe
    except Exception as e:
        print(f"Error normalizing vikhyatk/chartqa item: {e}")
        return None, None

def normalize_lmms_lab_chartqa(item: Dict[str, Any]) -> Tuple[Optional[Image.Image], Optional[Dict[str, Any]]]:
    """
    Normalizes an item from the 'lmms-lab/ChartQA' dataset.
    This dataset has one QA pair per row.
    """
    try:
        # Robustness check for the 'image' field (was 'img')
        if 'image' not in item or item['image'] is None:
            # print("Skipping item in lmms-lab/ChartQA: missing 'image' field.") # Optional: for debugging
            return None, None
            
        image = item['image']
        
        # Handle cases where 'image' might be bytes instead of a PIL object
        if isinstance(image, dict) and 'bytes' in image:
            import io
            image = Image.open(io.BytesIO(image['bytes']))
        elif not isinstance(image, Image.Image):
            # If it's not a PIL image and not a dict with bytes, we can't process it.
            # print(f"Skipping item in lmms-lab/ChartQA: 'image' field is not a PIL Image. Type: {type(image)}") # Optional: for debugging
            return None, None

        qa_pairs = [{
            "question": item['question'],
            "answer": item['answer'],
            "reasoning": None # No reasoning provided
        }]
        
        recipe = {
            "plot_type": item.get('type', 'chart_general'), # Use 'type' field
            "title": item.get('title'), # Some items might have a title
            "data_params": None, # No raw data provided
            "qa_pairs": qa_pairs
        }
        return image, recipe
    except Exception as e:
        print(f"Error normalizing lmms-lab/ChartQA item: {e}")
        return None, None

def normalize_scienceqa(item: Dict[str, Any]) -> Tuple[Optional[Image.Image], Optional[Dict[str, Any]]]:
    """
    Normalizes an item from the 'ScienceQA' dataset.
    This provides images, choices, and explanations (for reasoning).
    """
    try:
        image_data = item['image']
        
        # Skip items without images, as this is for a VLM
        if image_data is None:
            return None, None
        
        # Handle images stored as bytes (common in parquet)
        if isinstance(image_data, dict) and 'bytes' in image_data:
            image = Image.open(io.BytesIO(image_data['bytes']))
        elif isinstance(image_data, Image.Image):
            image = image_data
        else:
            # Can't process this image format
            return None, None
            
        question = item['question']
        choices = item['choices']
        answer_index = item['answer']
        correct_answer = choices[answer_index]
        reasoning = item.get('solution') # This is our reasoning trace! (was 'explanation')
        
        qa_pairs = [{
            "question": question,
            "answer": correct_answer,
            "reasoning": reasoning,
            "context_choices": choices # Store choices for context
        }]
        
        recipe = {
            "plot_type": "scientific_diagram",
            "title": item.get('hint'), # Use hint as a title/context
            "data_params": {"context_text": item.get('hint')},
            "qa_pairs": qa_pairs
        }
        return image, recipe
    except Exception as e:
        print(f"Error normalizing ScienceQA item: {e}")
        return None, None

def normalize_spiqa(item: Dict[str, Any]) -> Tuple[Optional[Image.Image], Optional[Dict[str, Any]]]:
    """
    Normalizes an item from the 'google/spiqa' dataset.
    This is for scientific paper figures.
    """
    try:
        # Use 'reference_figure' to get the key for 'all_figures'
        ref_fig_id = item.get('reference_figure')
        figures_dict = item.get('all_figures')

        if not ref_fig_id or not figures_dict:
            return None, None # Skip if no figure reference or dict

        image = figures_dict.get(ref_fig_id)
        
        if image is None:
            return None, None # Skip if the referenced figure isn't in the dict
            
        # Handle cases where image might be bytes
        if isinstance(image, dict) and 'bytes' in image:
            image = Image.open(io.BytesIO(image['bytes']))
        elif not isinstance(image, Image.Image):
            return None, None # Skip if not a processable image
        
        qa_pairs = [{
            "question": item['question'], # was 'QUESTION'
            "answer": item['answer'], # was 'ANSWER'
            "reasoning": item.get('rationale') # was 'REASONING'
        }]
        
        recipe = {
            "plot_type": "scientific_figure_table",
            "title": item.get('reference_figure'), # Use ref figure as title
            "data_params": {"paper_id": item.get('paper_id')},
            "qa_pairs": qa_pairs
        }
        return image, recipe
    except Exception as e:
        print(f"Error normalizing spiqa item: {e}")
        return None, None

# --- Helper Function to Read Existing Data ---

def read_existing_metadata(path: Path) -> set:
    """Reads the existing metadata file and returns a set of image_paths."""
    existing_paths = set()
    if not path.exists():
        return existing_paths
        
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                record = json.loads(line)
                if 'image_path' in record:
                    existing_paths.add(record['image_path'])
            except json.JSONDecodeError:
                print(f"Warning: Skipping corrupted line in {path}")
                
    return existing_paths

# --- Main Processing Function ---

def main():
    """
    Main function to download, process, and unify datasets.
    """
    # Create output directories
    os.makedirs(IMAGES_DIR, exist_ok=True)
    
    print(f"--- Starting Dataset Unification ---")
    print(f"Output directory: {OUTPUT_DIR}")
    
    total_items = 0
    total_skipped = 0 # Track skipped items
    total_already_exists = 0 # Track items we already processed
    
    # --- Get Hugging Face Token ---
    # This is required for gated datasets like derek-ai/ScienceQA_IMG
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("--- ERROR ---")
        print("HF_TOKEN environment variable not set. This is required to access gated datasets.")
        print("1. Go to https://huggingface.co/settings/tokens to generate an access token (with 'read' permissions).")
        print("2. Set the environment variable in your terminal: export HF_TOKEN='your_token_here'")
        print("Exiting.")
        exit(1)
    
    # --- Read existing metadata to prevent duplicates ---
    print(f"Reading existing metadata from {METADATA_PATH} to prevent duplicates...")
    processed_set = read_existing_metadata(METADATA_PATH)
    print(f"Found {len(processed_set)} existing items.")
    
    # Open the metadata file to write to
    with open(METADATA_PATH, 'a', encoding='utf-8') as metadata_file: # Changed 'w' to 'a'
        
        for dataset_name, config in DATASET_CONFIG.items():
            print(f"\nProcessing dataset: {dataset_name}")
            try:
                # Load the dataset from Hugging Face
                dataset = datasets.load_dataset(
                    dataset_name,
                    name=config.get("config_name"),  # Use config name if present
                    token=hf_token,  # Pass the authentication token
                    trust_remote_code=config["trust_remote_code"]
                )
                
                # --- DEBUG: Print available splits ---
                print(f"  Available splits for {dataset_name}: {list(dataset.keys())}")
                # --- End Debug ---

                for split in config["splits"]:
                    if split not in dataset:
                        print(f"  Split '{split}' not found in {dataset_name}. Skipping.")
                        continue
                        
                    print(f"  Processing split: {split}...")
                    
                    split_skipped = 0 # Track skipped items per split
                    
                    # Iterate over each item in the dataset split with a progress bar
                    for i, item in enumerate(tqdm.tqdm(dataset[split], desc=f"  {split}")):  # Changed to tqdm.tqdm
                        
                        # --- Check if item already exists ---
                        # Sanitize dataset name for file path
                        sane_name = re.sub(r'[^a-zA-Z0-9_-]', '_', dataset_name)
                        unique_id = f"{sane_name}_{split}_{i}"
                        image_path_rel = f"images/{unique_id}.png"
                        
                        if image_path_rel in processed_set:
                            total_already_exists += 1
                            continue
                        # --- End check ---
                        
                        try:
                            image, recipe = None, None
                            
                            # Route to the correct normalization function
                            if dataset_name == "vikhyatk/chartqa":
                                image, recipe = normalize_vikhyatk_chartqa(item)
                            elif dataset_name == "lmms-lab/ChartQA":
                                image, recipe = normalize_lmms_lab_chartqa(item)
                            elif dataset_name in ["HuggingFaceM4/ScienceQA", "derek-ai/ScienceQA_IMG", "data-layer/ScienceQA", "derek-thomas/ScienceQA"]: # Handle all names
                                image, recipe = normalize_scienceqa(item)
                            elif dataset_name == "google/spiqa":
                                image, recipe = normalize_spiqa(item)

                            # Skip if normalization failed or if it's not a VQA item
                            if image is None or recipe is None:
                                split_skipped += 1
                                continue

                            # --- Save Image ---
                            image_path_abs = OUTPUT_DIR / image_path_rel
                            
                            # Ensure image is in RGB format for consistency
                            if image.mode != 'RGB':
                                image = image.convert('RGB')
                                
                            image.save(image_path_abs)

                            # --- Create and Write Metadata Record ---
                            record = {
                                "image_path": image_path_rel,
                                "source_dataset": dataset_name,
                                "source_split": split,
                                "original_id": i, # Use index as original ID
                                "source_recipe": recipe # This matches your 'source_recipe' structure
                            }
                            
                            # Write the unified record as a JSON line
                            metadata_file.write(json.dumps(record) + '\n')
                            total_items += 1

                        except Exception as e:
                            # Log errors for individual items
                            print(f"\n[Error] Failed to process item {i} from {dataset_name}/{split}: {e}")
                    
                    if split_skipped > 0:
                        print(f"  Skipped {split_skipped} items from {split} (e.g., text-only questions).")
                    total_skipped += split_skipped
                            
            except Exception as e:
                # Log errors for entire datasets
                print(f"\n[Error] Failed to load or process dataset {dataset_name}: {e}")

    print(f"\n--- Processing Complete ---")
    print(f"Unified dataset saved to: {OUTPUT_DIR}")
    print(f"New items processed and saved: {total_items}")

    print(f"Items skipped (e.g., text-only): {total_skipped}")
    print(f"Items already existing (skipped): {total_already_exists}")
    print(f"Images: {IMAGES_DIR}")
    print(f"Metadata: {METADATA_PATH}")

if __name__ == "__main__":
    # Install dependencies if needed
    try:
        import datasets
        import tqdm  # Changed from "from tqdm import tqdm"
        from PIL import Image
    except ImportError:
        print("Missing required libraries. Please install them:")
        print("pip install datasets pillow tqdm")
        exit(1)
        
    main()



