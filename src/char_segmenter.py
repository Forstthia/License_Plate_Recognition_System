import numpy as np
import cv2

EXPECTED_CHAR_COUNT = 7

def _normalize_char_image(char_img):
    """将分割字符标准化为更接近训练集的黑底白字形式。"""
    if char_img is None or char_img.size == 0:
        return None

    # 当前字符图是白底黑字，先转成黑底白字以匹配训练集分布
    inverted = 255 - char_img
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((inverted > 0).astype(np.uint8), connectivity=8)
    cleaned_mask = np.zeros_like(inverted, dtype=np.uint8)
    if num_labels > 1:
        component_areas = stats[1:, cv2.CC_STAT_AREA]
        largest_area = int(component_areas.max()) if component_areas.size > 0 else 0
        min_area = max(10, int(largest_area * 0.12))
        for label_idx in range(1, num_labels):
            area = stats[label_idx, cv2.CC_STAT_AREA]
            if area >= min_area:
                cleaned_mask[labels == label_idx] = 255
    else:
        cleaned_mask = inverted.copy()

    mask = cleaned_mask > 0
    if not np.any(mask):
        return cv2.resize(inverted, (32, 64))

    ys, xs = np.where(mask)
    y1, y2 = ys.min(), ys.max() + 1
    x1, x2 = xs.min(), xs.max() + 1
    cropped = cleaned_mask[y1:y2, x1:x2]

    # 在黑色画布上居中放置，尽量让字符主体铺满画布以贴近训练集分布
    canvas = np.zeros((64, 32), dtype=np.uint8)
    ch, cw = cropped.shape[:2]
    scale = min((64 - 4) / max(ch, 1), (32 - 4) / max(cw, 1))
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    resized = cv2.resize(cropped, (new_w, new_h))

    y_offset = (64 - new_h) // 2
    x_offset = (32 - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return cv2.dilate(canvas, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)

def _refine_char_regions(char_regions, projection, expected_char_count=EXPECTED_CHAR_COUNT):
    """基于投影结果轻度修正异常窄段和异常宽段。"""
    if not char_regions:
        return char_regions

    widths = [end - start for start, end in char_regions]
    if not widths:
        return char_regions

    total_span = char_regions[-1][1] - char_regions[0][0]
    expected_width = max(total_span / expected_char_count, 1.0)
    median_width = float(np.median(widths))
    min_keep_width = max(10, int(expected_width * 0.35))
    refined = char_regions[:]

    # 车牌左右边框、铆钉或反光边缘容易被投影法识别成窄字符。
    # 只在段数超出期望时裁掉边缘窄段，保留原本“投影法分割”的主体逻辑。
    while len(refined) > expected_char_count:
        widths_local = [end - start for start, end in refined]
        left_is_noise = widths_local[0] < min_keep_width
        right_is_noise = widths_local[-1] < min_keep_width
        if left_is_noise and (not right_is_noise or widths_local[0] <= widths_local[-1]):
            refined.pop(0)
        elif right_is_noise:
            refined.pop()
        else:
            break

    # 车牌第2位后常有分隔点，投影法偶尔会把它当成第3个窄字符。
    while len(refined) > expected_char_count and len(refined) > 3:
        widths_local = [end - start for start, end in refined]
        separator_idx = 2
        is_probable_separator = widths_local[separator_idx] < expected_width * 0.55
        has_normal_neighbors = (
            widths_local[separator_idx - 1] > expected_width * 0.55
            and widths_local[separator_idx + 1] > expected_width * 0.55
        )
        if is_probable_separator and has_normal_neighbors:
            refined.pop(separator_idx)
        else:
            break

    # 先优先移除明显偏窄的中间噪声段，避免把真正字符挤掉
    while len(refined) > expected_char_count:
        widths_local = [end - start for start, end in refined]
        smallest_idx = int(np.argmin(widths_local))
        is_edge_region = smallest_idx == 0 or smallest_idx == len(refined) - 1
        if widths_local[smallest_idx] < min_keep_width and not is_edge_region:
            refined.pop(smallest_idx)
        else:
            break

    if not refined:
        refined = char_regions[:]

    def remove_narrow_middle_region(regions):
        widths_local = [end - start for start, end in regions]
        narrow_indices = [
            idx for idx, width in enumerate(widths_local)
            if 0 < idx < len(regions) - 1 and width < min_keep_width
        ]
        if not narrow_indices:
            return regions, False

        smallest_idx = min(narrow_indices, key=lambda idx: widths_local[idx])
        new_regions = regions[:smallest_idx] + regions[smallest_idx + 1:]
        return new_regions, True

    def fill_missing_region_by_expected_layout(regions):
        if len(regions) != expected_char_count - 1:
            return regions, False

        boundaries = [regions[0][0]]
        for _, end in regions:
            boundaries.append(end)

        widths_local = [end - start for start, end in regions]
        gap_scores = []
        for idx in range(len(regions) - 1):
            current_end = regions[idx][1]
            next_start = regions[idx + 1][0]
            gap = next_start - current_end
            combined_width = regions[idx + 1][1] - regions[idx][0]
            gap_scores.append((gap, combined_width, idx))

        if not gap_scores:
            return regions, False

        # 优先在“间隔偏大且相邻两段总体偏宽”的位置补一个字符
        best_gap, best_combined, best_idx = max(gap_scores, key=lambda item: (item[0], item[1]))
        left_start = regions[best_idx][0]
        right_end = regions[best_idx + 1][1]
        if right_end - left_start < expected_width * 1.6:
            return regions, False

        target_split = int(round((left_start + right_end) / 2.0))
        search_half_window = max(6, int(expected_width * 0.18))
        search_start = max(left_start + min_keep_width, target_split - search_half_window)
        search_end = min(right_end - min_keep_width, target_split + search_half_window)
        if search_end <= search_start:
            return regions, False

        local_projection = projection[search_start:search_end]
        split_pos = search_start + int(np.argmin(local_projection))
        if split_pos - left_start < min_keep_width or right_end - split_pos < min_keep_width:
            split_pos = target_split
            if split_pos - left_start < min_keep_width or right_end - split_pos < min_keep_width:
                return regions, False

        new_regions = (
            regions[:best_idx]
            + [(left_start, split_pos), (split_pos, right_end)]
            + regions[best_idx + 2:]
        )
        return new_regions, True

    def split_widest_region(regions):
        widths_local = [end - start for start, end in regions]
        widest_idx = int(np.argmax(widths_local))
        start, end = regions[widest_idx]
        width = end - start
        target_width = max(expected_width, median_width, 1.0)
        if width < target_width * 1.55:
            return regions, False

        search_start = start + max(6, int(width * 0.3))
        search_end = end - max(6, int(width * 0.3))
        if search_end <= search_start:
            return regions, False

        valley_offset = int(np.argmin(projection[search_start:search_end]))
        split_pos = search_start + valley_offset
        if split_pos - start < min_keep_width or end - split_pos < min_keep_width:
            split_pos = start + width // 2
            if split_pos - start < min_keep_width or end - split_pos < min_keep_width:
                return regions, False

        new_regions = regions[:widest_idx] + [(start, split_pos), (split_pos, end)] + regions[widest_idx + 1:]
        return new_regions, True

    while len(refined) < expected_char_count:
        refined, changed = split_widest_region(refined)
        if not changed:
            break

    # 即使当前已经达到期望段数，也可能是“窄噪声段 + 宽连体段”的假结果
    # 这种情况下先删掉中间窄噪声，再把最宽连体段拆回一个字符
    if len(refined) == expected_char_count:
        widths_local = [end - start for start, end in refined]
        widest_width = max(widths_local) if widths_local else 0
        has_narrow_middle = any(
            0 < idx < len(refined) - 1 and width < min_keep_width
            for idx, width in enumerate(widths_local)
        )
        if has_narrow_middle and widest_width > max(expected_width, median_width) * 1.55:
            refined, removed = remove_narrow_middle_region(refined)
            if removed:
                refined, _ = split_widest_region(refined)

    if len(refined) == expected_char_count - 1:
        refined, _ = fill_missing_region_by_expected_layout(refined)

    while len(refined) > expected_char_count:
        widths_local = [end - start for start, end in refined]
        smallest_idx = int(np.argmin(widths_local))
        is_edge_region = smallest_idx == 0 or smallest_idx == len(refined) - 1
        if widths_local[smallest_idx] <= min_keep_width and not is_edge_region:
            refined.pop(smallest_idx)
        else:
            break

    return refined

def segment_characters(cleaned_binary_plate, expected_char_count=EXPECTED_CHAR_COUNT):
    """(e) 垂直投影法切割字符"""
    # 由于二值化后字符是黑色(0)，背景是白色(255)
    # 投影前先反向，使字符变成白色便于检测
    inverted_plate = 255 - cleaned_binary_plate
    projection = np.sum(inverted_plate, axis=0)
    threshold = np.max(projection) * 0.10
    
    char_regions = []
    in_char = False
    start_idx = 0
    
    for i, val in enumerate(projection):
        if val > threshold and not in_char:
            in_char = True
            start_idx = i
        elif val <= threshold and in_char:
            in_char = False
            if i - start_idx > 8: # 过滤极窄的噪点
                char_regions.append((start_idx, i))

    if in_char and len(projection) - start_idx > 8:
        char_regions.append((start_idx, len(projection)))

    char_regions = _refine_char_regions(char_regions, projection, expected_char_count)
                
    chars = []
    # 普通蓝牌通常7位，新能源绿牌通常8位；仍然使用投影法切割。
    for (start, end) in char_regions[:expected_char_count]:
        # 使用原始的二值化图，不要反向的
        region_width = end - start
        pad = max(2, int(region_width * 0.10))
        padded_start = max(0, start - pad)
        padded_end = min(cleaned_binary_plate.shape[1], end + pad)
        char_img = cleaned_binary_plate[:, padded_start:padded_end]
        char_img = _normalize_char_image(char_img)
        if char_img is not None:
            chars.append(char_img)
    return chars
