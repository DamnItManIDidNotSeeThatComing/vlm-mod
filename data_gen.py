import os
import json
import random
import time
from pathlib import Path
from typing import Dict, Any, Tuple
import asyncio
import re

import numpy as np
import matplotlib
matplotlib.use('Agg') # Use a non-interactive backend for thread safety
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance
import io
from tqdm.asyncio import tqdm
import openai

# --- Configuration ---
N_TOTAL = 10000
CONCURRENCY_LIMIT = 20
# Delay is now managed by the key manager, but we can keep a small one here.
DELAY_BETWEEN_REQUESTS_S = 1.0
OUTPUT_DIR = Path("synthetic_diagrams_large")
IMAGES_DIR = OUTPUT_DIR / "images"
METADATA_PATH = OUTPUT_DIR / "dataset.jsonl"
os.makedirs(IMAGES_DIR, exist_ok=True)

# --- Plotting Configuration ---
PLOT_TYPES = [
    "bar", "line", "scatter_fit", "dual_axis_line_bar", "regression",
    "heatmap", "contour", "pie", "stacked_bar", "area"
]
COLOR_PALETTES = [
    plt.cm.viridis, plt.cm.plasma, plt.cm.inferno, plt.cm.magma,
    plt.cm.cividis, plt.cm.coolwarm, plt.cm.bwr, plt.cm.seismic
]

# --- OpenAI API Configuration ---
GOOGLE_OPENAI_COMPATIBLE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GOOGLE_MODEL = "gemini-2.0-flash"
GOOGLE_API_KEYS = os.environ.get("GOOGLE_API_KEYS", "").split(',')
if not all(key.strip() for key in GOOGLE_API_KEYS):
    raise ValueError("GOOGLE_API_KEYS environment variable is not set or is empty.")

# --- NEW: API Key Manager for Rate Limiting ---
class ApiKeyManager:
    """
    Manages a pool of API keys to gracefully handle rate-limiting.
    
    When a key hits a rate limit, it is temporarily deactivated for a specified
    duration. The manager will provide an active key or wait if all are deactivated.
    """
    def __init__(self, api_keys: list[str]):
        if not api_keys:
            raise ValueError("API key list cannot be empty.")
        self.keys = [{"key": key, "exhausted_until": 0.0} for key in api_keys]
        self.lock = asyncio.Lock()

    async def get_key(self) -> str:
        """Asynchronously gets an available API key, waiting if necessary."""
        async with self.lock:
            while True:
                # Find the key that will be available soonest
                best_key_info = min(self.keys, key=lambda k: k['exhausted_until'])
                
                now = time.time()
                if best_key_info['exhausted_until'] <= now:
                    return best_key_info['key']
                
                # If all keys are exhausted, sleep until the first one becomes available
                sleep_time = best_key_info['exhausted_until'] - now
                print(f"All API keys are rate-limited. Waiting for {sleep_time:.2f} seconds...")
                await asyncio.sleep(sleep_time)

    async def set_exhausted(self, key_str: str, retry_after_s: float):
        """Marks a specific key as exhausted for a duration."""
        async with self.lock:
            for key_info in self.keys:
                if key_info['key'] == key_str:
                    key_info['exhausted_until'] = time.time() + retry_after_s
                    print(f"Key ending in '...{key_str[-4:]}' rate-limited. Deactivating for {retry_after_s:.2f}s.")
                    break

# --- Prompt for Recipe Generation ---
BASE_PROMPT = """
You are an expert data scientist tasked with creating a diverse dataset of technical charts and diagrams.
You must output ONLY a valid JSON object (no markdown, no commentary).

Rules:
- Always include ALL required fields.
- Each chart must have 4-5 qa_pairs.
- The 'answer' MUST be calculated accurately from the 'data_params'.

Required fields by plot_type:
- line: {series: [{name, slope, intercept, noise}]}
- bar: {categories: [...], series: [{name, values: [...]}]}
- scatter_fit: {slope, intercept, num_points, noise}
- dual_axis_line_bar: {bar_series: {name, categories, values}, line_series: {name, values}, y2_axis: {label}}
- regression: {points: [{x, y}], regression_type: "linear"|"polynomial", degree (if polynomial)}
- heatmap: {data_matrix: [[...]], x_labels: [...], y_labels: [...]}
- contour: {data_matrix: [[...]], x_labels: [...], y_labels: [...]}
- pie: {labels: [...], sizes: [...]}
- stacked_bar: {categories: [...], series: [{name, values: [...]}]}
- area: {x_labels: [...], series: [{name, values: [...]}]}

Each JSON object must include: plot_type, scenario, title, data_params, qa_pairs and x_axis/y_axis where applicable.
"""
EXAMPLES_BY_TYPE = {
    "bar": """{"plot_type":"bar","scenario":"Quarterly sales","title":"Sales per Quarter","x_axis":{"label":"Quarter"},"y_axis":{"label":"Sales"},"data_params":{"categories":["Q1","Q2"],"series":[{"name":"Product A","values":[100,120]}]},"qa_pairs":[{"question":"Sales in Q2?","answer":"120","reasoning":"Find Q2 on x-axis, read bar height."}]}""",
    "pie": """{"plot_type":"pie","scenario":"Market share","title":"Market Share","data_params":{"labels":["A","B"],"sizes":[60,40]},"qa_pairs":[{"question":"Largest share?","answer":"A","reasoning":"'A' has the largest slice."}]}""",
    "stacked_bar": """{"plot_type":"stacked_bar","scenario":"Sales by region","title":"Regional Sales","x_axis":{"label":"Quarter"},"y_axis":{"label":"Sales"},"data_params":{"categories":["Q1"],"series":[{"name":"North","values":[10]},{"name":"South","values":[8]}]},"qa_pairs":[{"question":"Total sales in Q1?","answer":"18","reasoning":"Sum segments in Q1 bar (10+8)."}]}""",
    "area": """{"plot_type":"area","scenario":"Website traffic","title":"Weekly Traffic","x_axis":{"label":"Day"},"y_axis":{"label":"Visitors"},"data_params":{"x_labels":["Mon","Tue"],"series":[{"name":"Organic","values":[500,550]}]},"qa_pairs":[{"question":"Traffic on Tue?","answer":"550","reasoning":"Find Tue on x-axis, read line height."}]}"""
}

# --- Utilities & Validation ---
# ... (These functions remain unchanged) ...
def apply_distortions(img: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
    aug_meta = {}
    if random.random() > 0.5:
        enhancer = ImageEnhance.Contrast(img)
        factor = random.uniform(0.7, 1.3)
        img = enhancer.enhance(factor)
        aug_meta['contrast'] = factor
    return img, aug_meta

def save_image(aug_img: Image.Image, base_name: str) -> str:
    img_path = IMAGES_DIR / f"{base_name}.png"
    aug_img.save(img_path)
    return str(img_path)

async def append_metadata(example: Dict[str, Any], lock: asyncio.Lock):
    async with lock:
        with open(METADATA_PATH, 'a') as f:
            f.write(json.dumps(example) + '\n')

def validate_and_coerce_recipe(recipe: Dict[str, Any]) -> Dict[str, Any]:
    if not recipe: return None
    required_keys = ["plot_type", "scenario", "title", "data_params", "qa_pairs"]
    if not all(key in recipe for key in required_keys): return None
    return recipe

# --- LLM Calls (UPDATED) ---
async def get_chart_recipe_from_llm(plot_type: str, history: list, key_manager: ApiKeyManager) -> Dict[str, Any]:
    api_key = await key_manager.get_key()
    client = openai.AsyncOpenAI(base_url=GOOGLE_OPENAI_COMPATIBLE_BASE_URL, api_key=api_key)
    system_prompt = f"{BASE_PROMPT}\n{EXAMPLES_BY_TYPE.get(plot_type, '')}"
    user_prompt = f"Generate a new, random chart recipe for a '{plot_type}' chart.\nAvoid generating these recent types if possible: {history}.\nOnly output the raw JSON object."
    try:
        response = await client.chat.completions.create(model=GOOGLE_MODEL, messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}], temperature=0.9, max_tokens=2048)
        response_text = response.choices[0].message.content.strip().replace("```json", "").replace("```", "")
        return json.loads(response_text)
    except openai.RateLimitError as e:
        print(f"Rate limit error for key ending in '...{api_key[-4:]}'.")
        retry_after = 60.0  # Default retry delay
        try:
            error_details = e.response.json()
            retry_delay_str = error_details['error']['details'][-1]['retryInfo']['retryDelay']
            match = re.search(r'(\d+)', retry_delay_str)
            if match:
                retry_after = float(match.group(1)) + 2 # Add 2s buffer
        except (KeyError, IndexError, AttributeError, ValueError):
            print("Could not parse retry_after from error, using default 60s.")
        await key_manager.set_exhausted(api_key, retry_after)
        return None
    except Exception as e:
        print(f"LLM/JSON Error: {e}")
        return None

# --- Plotting Engine ---
# ... (This section remains unchanged) ...
def _generate_chart_image_sync(recipe: Dict[str, Any]) -> Image.Image:
    plot_type = recipe.get("plot_type")
    params = recipe.get("data_params", {})
    fig, ax = plt.subplots(figsize=(8, 6))
    color_map = random.choice(COLOR_PALETTES)

    try:
        if plot_type == "bar":
            categories = params.get("categories", [])
            series_list = params.get("series", [])
            x = np.arange(len(categories))
            width = 0.8 / len(series_list) if series_list else 0.8
            colors = color_map(np.linspace(0.2, 0.8, len(series_list)))
            for i, series in enumerate(series_list):
                offset = width * (i - (len(series_list) - 1) / 2)
                ax.bar(x + offset, series.get("values", []), width, label=series.get("name"), color=colors[i])
            ax.set_xticks(x)
            ax.set_xticklabels(categories)

        elif plot_type == "line":
            x = np.linspace(-10, 10, 100)
            series_list = params.get("series", [])
            colors = color_map(np.linspace(0.2, 0.8, len(series_list)))
            for i, series in enumerate(series_list):
                y = series.get("slope", 1) * x + series.get("intercept", 0) + np.random.normal(0, series.get("noise", 0), 100)
                ax.plot(x, y, label=series.get("name"), color=colors[i], linewidth=2)

        elif plot_type == "scatter_fit":
            num_points = params.get("num_points", 50)
            x_data = np.random.uniform(0, 20, num_points)
            y_data = params.get("slope", 1) * x_data + params.get("intercept", 0) + np.random.normal(0, params.get("noise", 1), num_points)
            ax.scatter(x_data, y_data, label='Data Points', color=color_map(0.25), alpha=0.7)
            m_fit, b_fit = np.polyfit(x_data, y_data, 1)
            ax.plot(np.sort(x_data), m_fit * np.sort(x_data) + b_fit, '-', label='Best-fit', color=color_map(0.9), linewidth=2.5)

        elif plot_type == "dual_axis_line_bar":
            bar_series = params.get("bar_series", {})
            line_series = params.get("line_series", {})
            categories = bar_series.get("categories", [])
            x = np.arange(len(categories))
            ax.bar(x, bar_series.get("values", []), width=0.6, label=bar_series.get("name"), color=color_map(0.25), alpha=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(categories)
            ax2 = ax.twinx()
            ax2.plot(x, line_series.get("values", []), 'o-', label=line_series.get("name"), color=color_map(0.9), linewidth=2)
            if "y2_axis" in recipe: ax2.set_ylabel(recipe["y2_axis"].get("label", "Secondary Y"))
            lines, labels = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax2.legend(lines + lines2, labels + labels2, loc='upper left')

        elif plot_type == "regression":
            points = params.get("points", [])
            x_data = np.array([p['x'] for p in points])
            y_data = np.array([p['y'] for p in points])
            ax.scatter(x_data, y_data, label='Data Points', color=color_map(0.25))
            reg_type = params.get("regression_type", "linear")
            x_fit = np.linspace(x_data.min(), x_data.max(), 100)
            if reg_type == "polynomial":
                degree = params.get("degree", 2)
                poly_fit = np.polyfit(x_data, y_data, degree)
                p = np.poly1d(poly_fit)
                ax.plot(x_fit, p(x_fit), '-', label=f'Poly Fit (Deg {degree})', color=color_map(0.9), linewidth=2)
            else: # Linear
                m_fit, b_fit = np.polyfit(x_data, y_data, 1)
                y_fit = m_fit * x_fit + b_fit
                ax.plot(x_fit, y_fit, '-', label='Linear Fit', color=color_map(0.9), linewidth=2)

        elif plot_type == "heatmap":
            data = np.array(params.get("data_matrix", [[]]))
            im = ax.imshow(data, cmap=color_map, origin='upper')
            fig.colorbar(im)
            if "x_labels" in params: ax.set_xticks(np.arange(len(params["x_labels"])), labels=params["x_labels"])
            if "y_labels" in params: ax.set_yticks(np.arange(len(params["y_labels"])), labels=params["y_labels"])

        elif plot_type == "contour":
            data = np.array(params.get("data_matrix", [[]]))
            x = np.arange(data.shape[1])
            y = np.arange(data.shape[0])
            X, Y = np.meshgrid(x, y)
            cs = ax.contour(X, Y, data, levels=10, cmap=color_map)
            ax.clabel(cs, inline=True, fontsize=8)

        elif plot_type == "pie":
            labels = params.get("labels", [])
            sizes = params.get("sizes", [])
            colors = color_map(np.linspace(0.2, 0.8, len(labels)))
            ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors)
            ax.axis('equal')

        elif plot_type == "stacked_bar":
            categories = params.get("categories", [])
            series_list = params.get("series", [])
            x = np.arange(len(categories))
            colors = color_map(np.linspace(0.2, 0.8, len(series_list)))
            bottom = np.zeros(len(categories))
            for i, series in enumerate(series_list):
                values = np.array(series.get("values", []))
                ax.bar(x, values, label=series.get("name"), color=colors[i], bottom=bottom)
                bottom += values
            ax.set_xticks(x)
            ax.set_xticklabels(categories)

        elif plot_type == "area":
            x_labels = params.get("x_labels", [])
            series_list = params.get("series", [])
            x = np.arange(len(x_labels))
            y_values = [s.get("values", []) for s in series_list]
            labels = [s.get("name") for s in series_list]
            ax.stackplot(x, y_values, labels=labels, colors=color_map(np.linspace(0.2, 0.8, len(series_list))), alpha=0.7)
            ax.set_xticks(x)
            ax.set_xticklabels(x_labels)

        ax.set_title(recipe.get("title", "Chart"))
        if "x_axis" in recipe: ax.set_xlabel(recipe["x_axis"].get("label", "X"))
        if "y_axis" in recipe: ax.set_ylabel(recipe["y_axis"].get("label", "Y"))
        ax.grid(True, linestyle='--', alpha=0.6)
        if plot_type not in ["heatmap", "contour", "pie", "dual_axis_line_bar"]:
            ax.legend()
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight')
        buf.seek(0)
        return Image.open(buf).convert('RGB')
    finally:
        plt.close(fig)

async def generate_chart_from_recipe(recipe: Dict[str, Any], base_name: str, lock: asyncio.Lock):
    pil_img = await asyncio.to_thread(_generate_chart_image_sync, recipe)
    aug_img, aug_meta = apply_distortions(pil_img)
    image_path = save_image(aug_img, base_name)
    example = {"image_path": image_path, "source_recipe": recipe, "augmentation_meta": aug_meta}
    await append_metadata(example, lock)

# --- Asynchronous Worker and Main Loop (UPDATED) ---
async def generate_one_chart_task(sem: asyncio.Semaphore, lock: asyncio.Lock, key_manager: ApiKeyManager):
    async with sem:
        await asyncio.sleep(DELAY_BETWEEN_REQUESTS_S * random.uniform(0.5, 1.5))
        for attempt in range(3):
            chosen_plot_type = random.choice(PLOT_TYPES)
            recipe_raw = await get_chart_recipe_from_llm(chosen_plot_type, [], key_manager)
            recipe = validate_and_coerce_recipe(recipe_raw)
            if recipe:
                base_name = f"chart_{int(time.time() * 1000)}_{random.randint(100,999)}_{recipe.get('plot_type', 'unknown')}"
                await generate_chart_from_recipe(recipe, base_name, lock)
                return True
            else:
                print(f"Invalid or failed recipe attempt {attempt + 1}, retrying...")
                await asyncio.sleep(1) # Small delay before retry
        print("Skipping chart after 3 failed attempts.")
        return False

async def main():
    if not METADATA_PATH.exists():
        METADATA_PATH.touch()

    key_manager = ApiKeyManager(GOOGLE_API_KEYS)
    sem = asyncio.Semaphore(CONCURRENCY_LIMIT)
    lock = asyncio.Lock()
    tasks = [generate_one_chart_task(sem, lock, key_manager) for _ in range(N_TOTAL)]
    
    print(f"--- Starting generation of {N_TOTAL} charts with {len(key_manager.keys)} API key(s) ---")
    results = await tqdm.gather(*tasks, desc="Generating Charts")
    print(f"\nGeneration complete. Success: {sum(results)}/{N_TOTAL}.")

if __name__ == "__main__":
    asyncio.run(main())
