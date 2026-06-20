import cv2
import numpy as np

def detect_plate_color_region(hsv_img):
    """
    检测车牌的颜色区域（蓝底或绿底）
    
    中国车牌颜色：
    - 蓝底：HSV范围 H:[100-130], S:[70-255], V:[50-255]
    - 绿底：HSV范围 H:[35-90], S:[70-255], V:[50-255]
    
    Returns:
        binary_mask: 颜色检测的二值化结果
        plate_type: 'blue', 'green', 'unknown'
    """
    # 蓝底车牌的HSV范围
    lower_blue = np.array([100, 70, 50])
    upper_blue = np.array([130, 255, 255])
    
    # 绿底车牌的HSV范围（新能源车）
    lower_green = np.array([35, 70, 50])
    upper_green = np.array([90, 255, 255])
    
    # 分别检测蓝色和绿色
    blue_mask = cv2.inRange(hsv_img, lower_blue, upper_blue)
    green_mask = cv2.inRange(hsv_img, lower_green, upper_green)
    
    # 合并两个掩码
    combined_mask = cv2.bitwise_or(blue_mask, green_mask)
    
    # 形态学处理：消除噪点，连接断裂区域
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    cleaned_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, kernel)
    
    # 判断主要颜色类型
    blue_pixels = cv2.countNonZero(blue_mask)
    green_pixels = cv2.countNonZero(green_mask)
    
    if blue_pixels > green_pixels:
        plate_type = 'blue'
    elif green_pixels > blue_pixels:
        plate_type = 'green'
    else:
        plate_type = 'unknown'
    
    return cleaned_mask, plate_type

def find_plate_candidates_by_color(img):
    """
    通过颜色特征找出所有可能的车牌区域
    
    Returns:
        List of (contour, color_type, confidence)
    """
    # 转换为HSV色彩空间
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # 检测颜色区域
    color_mask, primary_color = detect_plate_color_region(hsv)
    
    # 找轮廓
    contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        
        # 车牌的长宽比约 3.3:1
        if w == 0 or h == 0:
            continue
        aspect_ratio = float(w) / h
        
        # 过滤条件：长宽比 2.5-4.5，面积 > 1000
        if 2.5 < aspect_ratio < 4.5 and area > 1000:
            # 计算置信度（基于轮廓面积占bbox的比例）
            bbox_area = w * h
            confidence = area / bbox_area if bbox_area > 0 else 0
            
            candidates.append({
                'contour': cnt,
                'bbox': (x, y, w, h),
                'aspect_ratio': aspect_ratio,
                'area': area,
                'color': primary_color,
                'confidence': confidence
            })
    
    # 按置信度排序
    candidates.sort(key=lambda x: x['confidence'], reverse=True)
    return candidates

def visualize_color_detection(img, candidates):
    """
    可视化颜色检测结果
    
    绘制找到的所有车牌候选区域
    """
    result = img.copy()
    
    color_map = {
        'blue': (255, 0, 0),      # 蓝色边框
        'green': (0, 255, 0),     # 绿色边框
        'unknown': (0, 0, 255)    # 红色边框
    }
    
    for i, candidate in enumerate(candidates):
        x, y, w, h = candidate['bbox']
        color = color_map.get(candidate['color'], (128, 128, 128))
        
        # 绘制矩形框
        cv2.rectangle(result, (x, y), (x+w, y+h), color, 2)
        
        # 标注信息
        text = f"{candidate['color']} {candidate['confidence']:.2f}"
        cv2.putText(result, text, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return result
