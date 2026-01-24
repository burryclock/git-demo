"""
Systematic OCR experiment: study how character recognition accuracy varies
with font size and effective resolution.

This script renders a fixed paragraph using a handwriting-style font at
multiple font sizes, then simulates different effective resolutions by
downsampling the rendered image and resizing it back to a fixed canvas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import pytesseract
import matplotlib.pyplot as plt


CANVAS_SIZE = (1024, 1024)
BASE_DPI = 300
OUTPUT_DIR = Path("./outputs")
IMAGES_DIR = OUTPUT_DIR / "images"


def ensure_output_dirs() -> None:
    """Create output directories if they do not exist."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(text: str) -> str:
    """Normalize text for comparison.

    - Strip leading/trailing whitespace
    - Collapse consecutive whitespace to a single space
    """
    return " ".join(text.strip().split())


def edit_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance with dynamic programming."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    dp = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
    dp[:, 0] = np.arange(len(a) + 1)
    dp[0, :] = np.arange(len(b) + 1)

    for i, ca in enumerate(a, start=1):
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost,
            )
    return int(dp[-1, -1])


def char_accuracy(gt: str, pred: str) -> float:
    """Character-level accuracy = 1 - edit_distance / len(gt)."""
    gt_norm = normalize_text(gt)
    pred_norm = normalize_text(pred)
    if not gt_norm:
        return 0.0
    distance = edit_distance(gt_norm, pred_norm)
    return max(0.0, 1.0 - distance / len(gt_norm))


def is_ascii_char(ch: str) -> bool:
    """Return True if the character should use the ASCII font."""
    return ord(ch) < 128


def render_text_block(
    text: str,
    chinese_font_path: str,
    ascii_font_path: str,
    font_size_pt: int,
) -> Image.Image:
    """Render text onto a fixed canvas at base resolution.

    Font size and resolution are decoupled by rendering at a high base DPI
    and then simulating lower effective resolution via downsampling.
    Chinese characters use the SimSun font while ASCII characters use Times New Roman.
    """
    image = Image.new("L", CANVAS_SIZE, color=255)
    draw = ImageDraw.Draw(image)
    margin = 40
    max_width = CANVAS_SIZE[0] - 2 * margin
    x_cursor, y_cursor = margin, margin
    line_spacing = 4

    chinese_font = ImageFont.truetype(chinese_font_path, font_size_pt)
    ascii_font = ImageFont.truetype(ascii_font_path, font_size_pt)

    for ch in text:
        font = ascii_font if is_ascii_char(ch) else chinese_font
        if ch == "\n":
            x_cursor = margin
            y_cursor += font.size + line_spacing
            continue

        ch_width = draw.textlength(ch, font=font)
        if x_cursor + ch_width > max_width:
            x_cursor = margin
            y_cursor += font.size + line_spacing
        draw.text((x_cursor, y_cursor), ch, font=font, fill=0)
        x_cursor += ch_width
    return image


def generate_scaled_image(master: Image.Image, scale: float) -> Image.Image:
    """Downsample then upsample to simulate lower effective resolution."""
    if scale == 1.0:
        return master.copy()
    new_size = (
        max(1, int(master.size[0] * scale)),
        max(1, int(master.size[1] * scale)),
    )
    downsampled = master.resize(new_size, resample=Image.LANCZOS)
    upsampled = downsampled.resize(master.size, resample=Image.LANCZOS)
    return upsampled


def run_ocr_on_image(pil_image: Image.Image) -> str:
    """Run pytesseract OCR on the provided PIL image.

    Enable Chinese + English recognition simultaneously and use a paragraph-like
    page segmentation mode for multi-line text blocks.
    """
    return pytesseract.image_to_string(
        pil_image,
        lang="chi_sim+eng",
        config="--psm 6",
    )


def run_experiment(
    text: str,
    chinese_font_path: str,
    ascii_font_path: str,
    font_sizes_pt: List[int],
    resolution_scales: List[float],
    save_images: bool = True,
) -> pd.DataFrame:
    """Run the OCR experiment and return a table of accuracies."""
    ensure_output_dirs()
    results: Dict[Tuple[float, int], float] = {}

    for font_size in font_sizes_pt:
        master = render_text_block(text, chinese_font_path, ascii_font_path, font_size)
        for scale in resolution_scales:
            scaled = generate_scaled_image(master, scale)
            if save_images:
                filename = f"fontsize_{font_size}_scale_{scale:.2f}.png"
                scaled.save(IMAGES_DIR / filename)

            ocr_text = run_ocr_on_image(scaled)
            accuracy = char_accuracy(text, ocr_text)
            results[(scale, font_size)] = accuracy

    table = pd.DataFrame(
        {
            font_size: [results[(scale, font_size)] for scale in resolution_scales]
            for font_size in font_sizes_pt
        },
        index=[BASE_DPI * scale for scale in resolution_scales],
    )
    table.index.name = "effective_dpi"
    table.columns.name = "font_size_pt"
    return table


def save_heatmap(table: pd.DataFrame, path: Path) -> None:
    """Save a heatmap visualization of the accuracy table."""
    plt.figure(figsize=(8, 6))
    plt.imshow(table.values, cmap="viridis", aspect="auto", origin="lower")
    plt.colorbar(label="Character Accuracy")
    plt.xticks(range(len(table.columns)), table.columns)
    plt.yticks(range(len(table.index)), [f"{int(dpi)}" for dpi in table.index])
    plt.xlabel("Font Size (pt)")
    plt.ylabel("Effective DPI")
    plt.title("OCR Accuracy vs Font Size and Resolution")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main() -> None:
    """Configure and run the OCR experiment."""
    chinese_font_path = "./fonts/SimSun.ttf"
    ascii_font_path = "./fonts/TimesNewRoman.ttf"
    font_sizes_pt = [6, 8, 10, 12, 14]
    resolution_scales = [1.0, 0.75, 0.5, 0.33]

    text = (
        "本测试文本用于系统评估OCR在不同字号和分辨率条件下的识别性能。"
        "The experiment analyzes character recognition accuracy across font sizes and image resolutions. "
        "包含数字1234567890，以及常见标点符号，用于验证模型稳定性。"
    )

    table = run_experiment(
        text,
        chinese_font_path,
        ascii_font_path,
        font_sizes_pt,
        resolution_scales,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "ocr_accuracy_table.csv"
    table.to_csv(csv_path)

    heatmap_path = OUTPUT_DIR / "ocr_accuracy_heatmap.png"
    save_heatmap(table, heatmap_path)

    print("OCR accuracy table:")
    print(table)
    print(f"Saved CSV to {csv_path}")
    print(f"Saved heatmap to {heatmap_path}")


if __name__ == "__main__":
    main()
