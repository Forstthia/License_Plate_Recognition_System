import cv2
import numpy as np

def apply_gamma_correction(image, gamma=0.5):
    """(d) 伽马变换提亮暗部"""
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def locate_license_plate(gray_img):
    """(c) Sobel垂直边缘 + 形态学闭运算定位车牌"""
    contour, rect, _ = locate_license_plate_with_debug(gray_img)
    return contour, rect

def locate_license_plate_with_debug(gray_img):
    """返回定位结果以及中间调试图。"""
    original_gray = gray_img
    scale = 1.0
    img_h, img_w = gray_img.shape[:2]

    # 对超高分辨率图片做等比例缩放，使固定核尺寸仍处于有效工作尺度
    max_dim = max(img_h, img_w)
    target_max_dim = 1600
    if max_dim > target_max_dim:
        scale = target_max_dim / float(max_dim)
        resized_w = max(1, int(round(img_w * scale)))
        resized_h = max(1, int(round(img_h * scale)))
        gray_img = cv2.resize(gray_img, (resized_w, resized_h))

    sobel_x = cv2.Sobel(gray_img, cv2.CV_16S, 1, 0, ksize=3)
    abs_x = cv2.convertScaleAbs(sobel_x)
    _, binary = cv2.threshold(abs_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 使用横向矩形核连通字符区域，但避免把车牌与下方保险杠横条过度粘连
    close_width = 21
    close_height = 3
    if scale < 1.0:
        close_width = 25
        close_height = 5
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_width, close_height))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2))
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)
    
    candidate_vis = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_contour = None
    best_rect = None
    best_score = -1.0
    img_h, img_w = gray_img.shape[:2]
    for cnt in contours:
        rect = cv2.minAreaRect(cnt)
        width, height = rect[1]
        if width == 0 or height == 0:
            continue
        aspect_ratio = max(width, height) / min(width, height)
        area = width * height

        box = cv2.boxPoints(rect)
        box = np.int32(box)
        # 蓝牌长宽比过滤
        if 2.0 < aspect_ratio < 5.0 and area > 1500:
            cv2.drawContours(candidate_vis, [box], 0, (0, 255, 0), 2)
            center_x, center_y = rect[0]
            angle = rect[2]
            normalized_angle = min(abs(angle), abs(90 - abs(angle)))
            x, y, bw, bh = cv2.boundingRect(cnt)
            roi = gray_img[y:y + bh, x:x + bw]
            mean_intensity = float(np.mean(roi)) if roi.size > 0 else 255.0
            contour_area = cv2.contourArea(cnt)
            extent = contour_area / (bw * bh) if bw * bh > 0 else 0.0

            # 过滤明显不可能是车牌的候选：过高、过宽、过斜、过高/过低或严重贴边
            if (
                bw > img_w * 0.46
                or bw < img_w * 0.12
                or bh > img_h * 0.11
                or bh < img_h * 0.025
                or center_y < img_h * 0.34
                or center_y > img_h * 0.76
                or center_x < img_w * 0.18
                or center_x > img_w * 0.82
                or normalized_angle > 24
            ):
                cv2.drawContours(candidate_vis, [box], 0, (0, 165, 255), 2)
                continue

            center_bias = 1.0 - min(abs(center_x - img_w / 2) / (img_w / 2), 1.0)
            # 车牌通常位于图像中下部，但需要兼容后视角/高位拍摄的更高车牌
            target_y = img_h * 0.52
            y_bias = 1.0 - min(abs(center_y - target_y) / (img_h * 0.28), 1.0)
            area_score = 1.0 - min(abs(area - (img_w * img_h * 0.018)) / (img_w * img_h * 0.018), 1.0)
            ratio_score = 1.0 - min(abs(aspect_ratio - 3.2) / 3.2, 1.0)
            angle_score = 1.0 - min(normalized_angle / 24.0, 1.0)
            # 蓝牌在灰度图上通常偏暗，同时有效候选不应过于稀疏
            darkness_score = 1.0 - min(mean_intensity / 255.0, 1.0)
            extent_score = min(extent / 0.55, 1.0)
            score = (
                0.36 * ratio_score
                + 0.14 * area_score
                + 0.20 * center_bias
                + 0.18 * y_bias
                + 0.06 * angle_score
                + 0.05 * darkness_score
                + 0.01 * extent_score
            )
            if score > best_score:
                best_score = score
                best_contour = cnt
                best_rect = rect
        else:
            cv2.drawContours(candidate_vis, [box], 0, (0, 0, 255), 1)

    if scale != 1.0 and best_contour is not None and best_rect is not None:
        best_contour = (best_contour.astype(np.float32) / scale).astype(np.int32)
        (cx, cy), (rw, rh), angle = best_rect
        best_rect = ((cx / scale, cy / scale), (rw / scale, rh / scale), angle)

    debug_images = {
        "gray": gray_img if scale == 1.0 else cv2.resize(gray_img, (original_gray.shape[1], original_gray.shape[0])),
        "sobel": abs_x if scale == 1.0 else cv2.resize(abs_x, (original_gray.shape[1], original_gray.shape[0])),
        "binary": binary if scale == 1.0 else cv2.resize(binary, (original_gray.shape[1], original_gray.shape[0])),
        "closed": closed if scale == 1.0 else cv2.resize(closed, (original_gray.shape[1], original_gray.shape[0])),
        "candidates": candidate_vis,
    }
    if scale != 1.0:
        debug_images["candidates"] = cv2.resize(candidate_vis, (original_gray.shape[1], original_gray.shape[0]))
    return best_contour, best_rect, debug_images

def perspective_transform(image, rect_points):
    """(a) 透视变换拉平车牌"""
    # 简单的点排序逻辑 (左上, 右上, 右下, 左下)
    s = rect_points.sum(axis=1)
    diff = np.diff(rect_points, axis=1)
    ordered_pts = np.zeros((4, 2), dtype="float32")
    ordered_pts[0] = rect_points[np.argmin(s)]
    ordered_pts[2] = rect_points[np.argmax(s)]
    ordered_pts[1] = rect_points[np.argmin(diff)]
    ordered_pts[3] = rect_points[np.argmax(diff)]
    
    width, height = 440, 140
    dst_pts = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(ordered_pts, dst_pts)
    return cv2.warpPerspective(image, M, (width, height))

def clean_plate(warped_plate):
    """(b) 自适应阈值 + 闭运算去污"""
    # 车牌外框和上下边缘反光会干扰局部阈值，先轻度裁掉边缘再做二值化
    h, w = warped_plate.shape[:2]
    top = max(0, int(h * 0.12))
    bottom = max(top + 1, int(h * 0.92))
    left = max(0, int(w * 0.03))
    right = max(left + 1, int(w * 0.97))
    plate_roi = warped_plate[top:bottom, left:right]

    hsv_roi = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv_roi, np.array([95, 45, 35]), np.array([135, 255, 255]))
    blue_ratio = cv2.countNonZero(blue_mask) / float(plate_roi.shape[0] * plate_roi.shape[1])

    if blue_ratio > 0.18:
        # 蓝牌白字在灰度图中容易只留下描边；饱和度通道能更稳定地区分蓝底和白字。
        plate_roi = hsv_roi[:, :, 1]
        threshold_type = cv2.THRESH_BINARY_INV
        invert_after_threshold = True
    else:
        plate_roi = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)
        threshold_type = cv2.THRESH_BINARY
        invert_after_threshold = False

    # 先做轻微平滑，尽量抑制蓝底纹理和局部毛刺对自适应阈值的干扰
    plate_roi = cv2.GaussianBlur(plate_roi, (3, 3), 0)

    # 使用 THRESH_BINARY (不反向): 字符深色->黑(0), 背景浅色->白(255)
    # 保持原始逻辑，仅把参数调回更利于保留字符笔画的范围
    binary = cv2.adaptiveThreshold(
        plate_roi,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        threshold_type,
        15,
        5,
    )
    if invert_after_threshold:
        binary = 255 - binary
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
