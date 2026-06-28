from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import re
import subprocess
from typing import Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageOps


OUTPUT_DIR = Path("outputs")
REGION_DIR = OUTPUT_DIR / "regions"
INFO_DIR = OUTPUT_DIR / "student_info"
CHINESE_TESSDATA = Path("/opt/homebrew/Cellar/tesseract-lang/4.1.0/share/tessdata")
ANSWER_LABELS = ["A", "B", "C", "D", "E"]
SUBJECTS = ["语文", "数学", "英语", "物理", "化学", "生物", "地理", "政治", "历史"]


@dataclass(frozen=True)
class RegionSpec:
    name: str
    box: Tuple[float, float, float, float]


REGION_SPECS: Tuple[RegionSpec, ...] = (
    RegionSpec("01_考生信息", (0.022, 0.075, 0.270, 0.331)),
    RegionSpec("02_注意事项", (0.270, 0.075, 0.449, 0.331)),
    RegionSpec("03_科目代码", (0.449, 0.075, 0.563, 0.331)),
    RegionSpec("04_准考证号", (0.563, 0.075, 0.988, 0.331)),
    RegionSpec("05_答案区_1_20", (0.022, 0.351, 0.988, 0.490)),
    RegionSpec("06_答案区_21_60", (0.022, 0.490, 0.988, 0.759)),
    RegionSpec("07_答案区_61_100", (0.022, 0.759, 0.988, 0.991)),
)

ANSWER_ROW_BOXES: Tuple[Tuple[float, float, float, float], ...] = (
    (0.022, 0.351, 0.988, 0.490),
    (0.022, 0.490, 0.988, 0.626),
    (0.022, 0.626, 0.988, 0.759),
    (0.022, 0.759, 0.988, 0.888),
    (0.022, 0.888, 0.988, 0.991),
)


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    REGION_DIR.mkdir(parents=True, exist_ok=True)
    INFO_DIR.mkdir(parents=True, exist_ok=True)


def read_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def write_image(path: Path, image: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=95)


def crop_by_ratio(image: Image.Image, box: Tuple[float, float, float, float]) -> Image.Image:
    w, h = image.size
    x1, y1, x2, y2 = box
    return image.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))


def crop_regions(image: Image.Image) -> Dict[str, Image.Image]:
    return {spec.name: crop_by_ratio(image, spec.box) for spec in REGION_SPECS}


def save_regions(image: Image.Image) -> Dict[str, Path]:
    ensure_output_dir()
    saved: Dict[str, Path] = {}
    for name, region in crop_regions(image).items():
        path = REGION_DIR / f"{name}.jpg"
        write_image(path, region)
        saved[name] = path
    return saved


def _dark_mask(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"))
    return gray < 90


def _dark_components(image: Image.Image) -> List[Tuple[int, int, int, int, int, float]]:
    mask = _dark_mask(image)
    h, w = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
    components: List[Tuple[int, int, int, int, int, float]] = []

    ys, xs = np.nonzero(mask)
    for start_x, start_y in zip(xs.tolist(), ys.tolist()):
        if seen[start_y, start_x] or not mask[start_y, start_x]:
            continue
        stack = [(start_x, start_y)]
        seen[start_y, start_x] = True
        min_x = max_x = start_x
        min_y = max_y = start_y
        area = 0

        while stack:
            x, y = stack.pop()
            area += 1
            if x < min_x:
                min_x = x
            elif x > max_x:
                max_x = x
            if y < min_y:
                min_y = y
            elif y > max_y:
                max_y = y

            for nx in (x - 1, x, x + 1):
                for ny in (y - 1, y, y + 1):
                    if nx == x and ny == y:
                        continue
                    if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((nx, ny))

        bw, bh = max_x - min_x + 1, max_y - min_y + 1
        fill = area / max(1, bw * bh)
        if 6 <= bw <= 38 and 5 <= bh <= 30 and 25 <= area <= 700 and fill >= 0.32:
            components.append((min_x, min_y, bw, bh, area, fill))

    return components


def _nearest_index(value: float, centers: Iterable[float]) -> Tuple[int, float]:
    distances = [abs(value - center) for center in centers]
    index = int(np.argmin(distances))
    return index, distances[index]


def _question_x_centers(width: int) -> List[float]:
    group_ranges = ((0.052, 0.232), (0.303, 0.466), (0.535, 0.700), (0.773, 0.932))
    centers: List[float] = []
    for start, end in group_ranges:
        centers.extend(np.linspace(width * start, width * end, 5).tolist())
    return centers


def _option_y_centers(height: int, row_index: int) -> np.ndarray:
    if row_index == 0:
        return np.linspace(height * 0.32, height * 0.86, 5)
    if row_index == 4:
        return np.array([height * 0.36, height * 0.53, height * 0.70, height * 0.79, height * 0.86])
    return np.linspace(height * 0.30, height * 0.86, 5)


def recognize_answers(answer_sheet: Image.Image) -> Tuple[Dict[int, str], Image.Image, List[Tuple[int, str, int, int]]]:
    answers: Dict[int, str] = {}
    marked_points: List[Tuple[int, str, int, int]] = []
    debug = answer_sheet.copy()
    draw = ImageDraw.Draw(debug)
    w, h = answer_sheet.size

    for row_index, box in enumerate(ANSWER_ROW_BOXES):
        x1, y1, x2, y2 = box
        left, top, right, bottom = int(w * x1), int(h * y1), int(w * x2), int(h * y2)
        row = answer_sheet.crop((left, top, right, bottom))
        row_w, row_h = row.size
        qx_centers = _question_x_centers(row_w)
        option_centers = _option_y_centers(row_h, row_index)

        for x, y, bw, bh, area, fill in _dark_components(row):
            cx, cy = x + bw / 2, y + bh / 2
            q_col, dx = _nearest_index(cx, qx_centers)
            opt_idx, dy = _nearest_index(cy, option_centers)
            if dx > row_w * 0.03 or dy > row_h * 0.10:
                continue
            if area < 35 or fill < 0.36:
                continue
            q_no = row_index * 20 + q_col + 1
            answer = ANSWER_LABELS[opt_idx]
            gx, gy = int(left + cx), int(top + cy)
            answers[q_no] = answer
            marked_points.append((q_no, answer, gx, gy))
            draw.ellipse((gx - 10, gy - 10, gx + 10, gy + 10), outline="red", width=2)
            draw.text((gx + 9, gy - 11), f"{q_no}{answer}", fill="red")

    return dict(sorted(answers.items())), debug, marked_points


def recognize_subject(image: Image.Image) -> str:
    subject = crop_by_ratio(image, REGION_SPECS[2].box)
    w, h = subject.size
    mask = _dark_mask(subject)
    scores: List[Tuple[int, int]] = []
    for index, _name in enumerate(SUBJECTS):
        cy = int(h * (0.22 + index * 0.083))
        x1, x2 = int(w * 0.58), int(w * 0.86)
        y1, y2 = max(0, cy - 12), min(h, cy + 12)
        scores.append((index, int(mask[y1:y2, x1:x2].sum())))
    row, score = max(scores, key=lambda item: item[1])
    if score < 10:
        return "未识别"
    return SUBJECTS[row]


def recognize_exam_number(image: Image.Image) -> str:
    region = crop_by_ratio(image, REGION_SPECS[3].box)
    w, h = region.size
    digit_centers_x = np.linspace(w * 0.06, w * 0.94, 11)
    row_centers_y = np.linspace(h * 0.225, h * 0.955, 10)

    digits: Dict[int, Tuple[int, int]] = {}
    for x, y, bw, bh, area, fill in _dark_components(region):
        cx, cy = x + bw / 2, y + bh / 2
        col, dx = _nearest_index(cx, digit_centers_x)
        row, dy = _nearest_index(cy, row_centers_y)
        if dx > w * 0.04 or dy > h * 0.055:
            continue
        if area < 35 or fill < 0.34:
            continue
        previous = digits.get(col)
        if previous is None or area > previous[1]:
            digits[col] = (row, area)

    return "".join(str(digits[index][0]) if index in digits else "?" for index in range(11))


def _preprocess_text_crop(image: Image.Image) -> Image.Image:
    processed = ImageOps.autocontrast(image.convert("L"))
    scale = 3
    return processed.resize((processed.width * scale, processed.height * scale), Image.Resampling.LANCZOS)


def _run_tesseract(image: Image.Image, name: str, lang: str, psm: int = 7, digits_only: bool = False) -> str:
    ensure_output_dir()
    crop_path = INFO_DIR / f"{name}.png"
    _preprocess_text_crop(image).save(crop_path)
    command = ["tesseract", str(crop_path), "stdout", "-l", lang, "--psm", str(psm)]
    if digits_only:
        command.extend(["-c", "tessedit_char_whitelist=0123456789"])
    env = None
    if lang == "chi_sim" and CHINESE_TESSDATA.exists():
        env = os.environ.copy()
        env["TESSDATA_PREFIX"] = str(CHINESE_TESSDATA)
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=10, env=env)
    except Exception:
        return ""
    if completed.returncode != 0:
        return ""
    return " ".join(line.strip() for line in completed.stdout.splitlines() if line.strip())


def _run_vision_ocr(image: Image.Image, name: str) -> str:
    ensure_output_dir()
    crop_path = INFO_DIR / f"{name}.png"
    _preprocess_text_crop(image).save(crop_path)
    script = Path(__file__).with_name("vision_ocr.swift")
    if not script.exists():
        return ""
    try:
        env = {"CLANG_MODULE_CACHE_PATH": str((OUTPUT_DIR / "swift_cache").resolve())}
        completed = subprocess.run(
            ["swift", str(script.resolve()), str(crop_path.resolve())],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
            env=env,
        )
    except Exception:
        return ""
    if completed.returncode != 0:
        return ""
    return " ".join(line.strip() for line in completed.stdout.splitlines() if line.strip())


def _clean_info_text(text: str) -> str:
    text = text.replace(" ", "").replace("：", "").replace(":", "").replace("_", "")
    text = re.sub(r"^(学校|姓名|座位号|班级|准考证号)", "", text)
    return text.strip(" .。-—_|")


def _clean_school_text(text: str) -> str:
    text = _clean_info_text(text)
    # Common handwritten OCR confusions in this card template.
    text = text.replace("中守", "中学").replace("中当", "中学").replace("中堂", "中学")
    return text


def _recognize_seat_digits(image: Image.Image) -> str:
    scaled = _preprocess_text_crop(image)
    arr = np.asarray(scaled)
    mask = arr < 150
    h, w = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
    components: List[Tuple[int, int, int, int, int]] = []

    ys, xs = np.nonzero(mask)
    for start_x, start_y in zip(xs.tolist(), ys.tolist()):
        if seen[start_y, start_x]:
            continue
        stack = [(start_x, start_y)]
        seen[start_y, start_x] = True
        px: List[int] = []
        py: List[int] = []
        while stack:
            x, y = stack.pop()
            px.append(x)
            py.append(y)
            for nx in (x - 1, x, x + 1):
                for ny in (y - 1, y, y + 1):
                    if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((nx, ny))
        min_x, max_x = min(px), max(px)
        min_y, max_y = min(py), max(py)
        bw, bh = max_x - min_x + 1, max_y - min_y + 1
        area = len(px)
        if area > 80 and bh > h * 0.25 and bw < w * 0.45:
            components.append((min_x, min_y, bw, bh, area))

    digits = ""
    for x, y, bw, bh, _area in sorted(components):
        if bw / max(1, bh) < 0.35:
            digits += "1"
        else:
            digit_crop = scaled.crop((max(0, x - 8), max(0, y - 8), min(w, x + bw + 8), min(h, y + bh + 8)))
            digits += re.sub(r"\D", "", _run_tesseract(digit_crop, "seat_digit", "snum", 10, True))[:1]
    return digits


def recognize_student_info(image: Image.Image, exam_number: str) -> Dict[str, str]:
    info = crop_by_ratio(image, REGION_SPECS[0].box)
    w, h = info.size
    boxes = {
        "学校": (0.36, 0.120, 0.95, 0.195),
        "姓名": (0.34, 0.290, 0.95, 0.395),
        "座位号": (0.48, 0.405, 0.70, 0.475),
    }
    result = {"学校": "", "姓名": "", "学号": exam_number, "座位号": ""}
    for key, (x1, y1, x2, y2) in boxes.items():
        crop = info.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))
        if key == "学校":
            text = _clean_school_text(_run_tesseract(crop, key, "chi_sim", 8))
        elif key == "姓名":
            text = _clean_info_text(_run_tesseract(crop, key, "chi_sim", 7))
        else:
            text = _recognize_seat_digits(crop) or _run_tesseract(crop, key, "snum", 7, True)
        if key == "座位号":
            match = re.search(r"\d+", text)
            result[key] = match.group(0) if match else text
        else:
            result[key] = text
    return result


def process_answer_card(path: Path) -> Dict[str, object]:
    ensure_output_dir()
    image = read_image(path)
    saved_regions = save_regions(image)
    answers, answer_debug, marks = recognize_answers(image)
    exam_number = recognize_exam_number(image)
    answer_debug_path = OUTPUT_DIR / "answers_marked.jpg"
    write_image(answer_debug_path, answer_debug)

    return {
        "image": image,
        "regions": saved_regions,
        "subject": recognize_subject(image),
        "exam_number": exam_number,
        "student_info": recognize_student_info(image, exam_number),
        "answers": answers,
        "answer_marks": marks,
        "answer_debug_path": answer_debug_path,
    }


def format_answers(answers: Dict[int, str]) -> str:
    lines: List[str] = []
    for start in range(1, 101, 10):
        parts = [f"{index}:{answers.get(index, '-')}" for index in range(start, start + 10)]
        lines.append("  ".join(parts))
    return "\n".join(lines)
