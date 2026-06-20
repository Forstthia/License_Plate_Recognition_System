"""
增强版车牌定位器。

保留原始边缘定位流程，只在成功定位到车牌后
基于车牌区域做颜色判别，避免颜色检测干扰定位结果。
"""

import cv2
import numpy as np
from src import image_processor as ip


def _detect_plate_color_from_roi(plate_bgr_roi):
    """在已定位的车牌区域内判断底色。"""
    if plate_bgr_roi is None or plate_bgr_roi.size == 0:
        return "unknown"

    hsv = cv2.cvtColor(plate_bgr_roi, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([100, 70, 50])
    upper_blue = np.array([130, 255, 255])
    lower_green = np.array([35, 70, 50])
    upper_green = np.array([90, 255, 255])

    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    blue_pixels = cv2.countNonZero(blue_mask)
    green_pixels = cv2.countNonZero(green_mask)
    total_pixels = plate_bgr_roi.shape[0] * plate_bgr_roi.shape[1]
    if total_pixels == 0:
        return "unknown"

    blue_ratio = blue_pixels / total_pixels
    green_ratio = green_pixels / total_pixels

    # 给一个最低占比，避免局部反光或背景颜色误判
    if blue_ratio > green_ratio and blue_ratio > 0.15:
        return "blue"
    if green_ratio > blue_ratio and green_ratio > 0.15:
        return "green"
    return "unknown"


def _locate_plate_by_color_fallback(bgr_img):
    """在原始边缘定位失败时，用蓝/绿底色生成一个兜底候选框。"""
    if bgr_img is None or bgr_img.size == 0:
        return None, None, "unknown"

    img_h, img_w = bgr_img.shape[:2]
    scale = 1.0
    work_img = bgr_img
    max_dim = max(img_h, img_w)
    if max_dim > 1600:
        scale = 1600 / float(max_dim)
        work_img = cv2.resize(bgr_img, (int(round(img_w * scale)), int(round(img_h * scale))))

    hsv = cv2.cvtColor(work_img, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, np.array([95, 45, 35]), np.array([135, 255, 255]))
    green_mask = cv2.inRange(hsv, np.array([35, 35, 35]), np.array([95, 255, 255]))

    best_rect = None
    best_contour = None
    best_color = "unknown"
    best_score = -1.0
    work_h, work_w = work_img.shape[:2]

    for color_type, mask in (("blue", blue_mask), ("green", green_mask)):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            rect = cv2.minAreaRect(cnt)
            width, height = rect[1]
            if width == 0 or height == 0:
                continue

            aspect_ratio = max(width, height) / min(width, height)
            area = width * height
            x, y, bw, bh = cv2.boundingRect(cnt)
            center_x, center_y = rect[0]
            contour_area = cv2.contourArea(cnt)
            extent = contour_area / (bw * bh) if bw * bh > 0 else 0.0
            normalized_angle = min(abs(rect[2]), abs(90 - abs(rect[2])))

            if (
                aspect_ratio < 2.0
                or aspect_ratio > 6.2
                or area < work_w * work_h * 0.0008
                or area > work_w * work_h * 0.08
                or bh < work_h * 0.012
                or bh > work_h * 0.16
                or bw < work_w * 0.045
                or normalized_angle > 28
                or extent < 0.18
            ):
                continue

            ratio_score = 1.0 - min(abs(aspect_ratio - 3.8) / 3.8, 1.0)
            center_score = 1.0 - min(abs(center_x - work_w / 2) / (work_w / 2), 1.0)
            area_score = min(area / (work_w * work_h * 0.01), 1.0)
            y_score = 1.0 - min(abs(center_y - work_h * 0.58) / (work_h * 0.45), 1.0)
            score = 0.42 * ratio_score + 0.22 * center_score + 0.22 * area_score + 0.14 * y_score

            if score > best_score:
                best_score = score
                best_rect = rect
                best_contour = cnt
                best_color = color_type

    if best_rect is None or best_contour is None:
        return None, None, "unknown"

    if scale != 1.0:
        best_contour = (best_contour.astype(np.float32) / scale).astype(np.int32)
        (cx, cy), (rw, rh), angle = best_rect
        best_rect = ((cx / scale, cy / scale), (rw / scale, rh / scale), angle)

    return best_contour, best_rect, best_color


def locate_license_plate_enhanced(gray_img, bgr_img):
    """
    兼容增强版接口，但不改变原始定位结果。

    Args:
        gray_img: 灰度图
        bgr_img: 原始BGR图

    Returns:
        contour: 车牌轮廓
        rect: 最小外接矩形
        color_type: 检测到的颜色类型('blue', 'green', 'unknown')
    """
    contour, rect = ip.locate_license_plate(gray_img)
    if contour is None or rect is None:
        return _locate_plate_by_color_fallback(bgr_img)

    box = cv2.boxPoints(rect)
    box = np.int32(box)
    x, y, w, h = cv2.boundingRect(box)

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(bgr_img.shape[1], x + w)
    y2 = min(bgr_img.shape[0], y + h)

    plate_roi = bgr_img[y1:y2, x1:x2]
    color_type = _detect_plate_color_from_roi(plate_roi)
    if color_type == "unknown":
        fallback_contour, fallback_rect, fallback_color = _locate_plate_by_color_fallback(bgr_img)
        if fallback_contour is not None and fallback_rect is not None:
            return fallback_contour, fallback_rect, fallback_color

    return contour, rect, color_type


def locate_license_plate_with_visualization(gray_img, bgr_img, show_steps=False):
    """带可视化的兼容接口。"""
    contour, rect, color_type = locate_license_plate_enhanced(gray_img, bgr_img)

    final_vis = bgr_img.copy()
    if contour is not None and rect is not None:
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        cv2.drawContours(final_vis, [box], 0, (0, 255, 0), 2)
        cv2.putText(
            final_vis,
            f"Color: {color_type}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

    vis_dict = {
        "color_detection": final_vis.copy(),
        "final_result": final_vis,
        "candidates": [],
    }
    return contour, rect, color_type, vis_dict
