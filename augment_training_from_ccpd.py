import os
import cv2
import numpy as np

from src import char_segmenter as cs
from src import image_processor as ip


SOURCE_DIRS = [
    r"data/raw_test_images/ccpd_blur",
    r"data/raw_test_images/ccpd_challenge",
    r"data/raw_test_images/ccpd_tilt",
    r"data/raw_test_images/ccpd_weather",
    r"data/CCPD2020/CCPD2020/ccpd_green/test",
]
OUTPUT_DIR = r"data/train_chars_dataset"
MAX_IMAGES_PER_DIR = 500
MAX_SAMPLES_PER_LABEL = 700

PROVINCES = [
    "wan", "hu", "jin", "yu", "ji", "meng", "liao", "jl", "hei", "su",
    "zhe", "jing", "min", "gan", "lu", "yu1", "e1", "xiang", "yue", "gui",
    "qiong", "cuan", "gui1", "yun", "zang", "sx", "gan1", "qing", "ning",
    "xin",
]
ALPHABETS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N",
    "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "0", "1",
    "2", "3", "4", "5", "6", "7", "8", "9",
]


def parse_ccpd_labels(file_name):
    """从 CCPD 文件名解析车牌标签索引。"""
    stem = os.path.splitext(os.path.basename(file_name))[0]
    parts = stem.split("-")
    if len(parts) < 5:
        return None

    label_indices = parts[4].split("_")
    if len(label_indices) < 7:
        return None

    try:
        labels = [PROVINCES[int(label_indices[0])]]
        labels.extend(ALPHABETS[int(idx)] for idx in label_indices[1:])
        return labels
    except (ValueError, IndexError):
        return None


def parse_ccpd_box(file_name):
    """从 CCPD 文件名解析四个车牌角点。"""
    stem = os.path.splitext(os.path.basename(file_name))[0]
    parts = stem.split("-")
    if len(parts) < 4:
        return None

    points = []
    for point_text in parts[3].split("_"):
        try:
            separator = "&" if "&" in point_text else ","
            x_text, y_text = point_text.split(separator)
            points.append([int(x_text), int(y_text)])
        except ValueError:
            return None

    if len(points) != 4:
        return None
    return np.array(points, dtype=np.int32)


def next_index(label_dir):
    existing = [
        os.path.splitext(name)[0]
        for name in os.listdir(label_dir)
        if name.lower().endswith((".jpg", ".png")) and os.path.splitext(name)[0].isdigit()
    ]
    if not existing:
        return 1
    return max(int(name) for name in existing) + 1


def main():
    saved = 0
    skipped = 0
    capped = 0
    label_counters = {}

    for source_dir in SOURCE_DIRS:
        if not os.path.isdir(source_dir):
            continue

        image_names = [
            name for name in os.listdir(source_dir)
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ][:MAX_IMAGES_PER_DIR]

        for image_name in image_names:
            labels = parse_ccpd_labels(image_name)
            box = parse_ccpd_box(image_name)
            if labels is None or box is None:
                skipped += 1
                continue

            image_path = os.path.join(source_dir, image_name)
            raw_img = cv2.imread(image_path)
            if raw_img is None:
                skipped += 1
                continue

            bright_img = ip.apply_gamma_correction(raw_img, gamma=0.5)
            warped_plate = ip.perspective_transform(bright_img, box)
            cleaned_plate = ip.clean_plate(warped_plate)
            expected_char_count = len(labels)
            chars = cs.segment_characters(cleaned_plate, expected_char_count=expected_char_count)
            if len(chars) != expected_char_count:
                skipped += 1
                continue

            for label, char_img in zip(labels, chars):
                label_dir = os.path.join(OUTPUT_DIR, label)
                os.makedirs(label_dir, exist_ok=True)
                if label not in label_counters:
                    label_counters[label] = next_index(label_dir)
                if label_counters[label] > MAX_SAMPLES_PER_LABEL:
                    capped += 1
                    continue

                save_name = f"ccpd_aug_{label_counters[label]:06d}.jpg"
                label_counters[label] += 1
                cv2.imwrite(os.path.join(label_dir, save_name), char_img)
                saved += 1

    print(f"saved chars: {saved}")
    print(f"skipped images: {skipped}")
    print(f"capped chars: {capped}")


if __name__ == "__main__":
    main()
