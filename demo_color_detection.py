"""
演示脚本：使用颜色特征检测车牌
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from src.color_detector import (
    detect_plate_color_region,
    find_plate_candidates_by_color, 
    visualize_color_detection
)
from src.plate_locator_enhanced import locate_license_plate_with_visualization
from src import image_processor as ip

def demo_color_detection(img_path):
    """演示颜色检测的全过程"""
    
    # 读取图片
    bgr_img = cv2.imread(img_path)
    if bgr_img is None:
        print(f"❌ 无法读取图片: {img_path}")
        return
    
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    
    print(f"\n📸 分析图片: {img_path}")
    print("=" * 60)
    
    # 【步骤1】颜色区域检测
    print("\n【步骤1】颜色检测...")
    color_mask, primary_color = detect_plate_color_region(hsv)
    print(f"✅ 检测到的主要颜色: {primary_color}")
    
    # 【步骤2】找到车牌候选
    print("\n【步骤2】查找车牌候选...")
    candidates = find_plate_candidates_by_color(bgr_img)
    print(f"✅ 找到 {len(candidates)} 个候选区域")
    for i, cand in enumerate(candidates):
        print(f"   候选 {i+1}: {cand['color']} 车牌, 置信度: {cand['confidence']:.2f}, "
              f"长宽比: {cand['aspect_ratio']:.2f}")
    
    # 【步骤3】传统定位方法对比
    print("\n【步骤3】与传统定位方法对比...")
    contour_old, rect_old = ip.locate_license_plate(gray)
    
    # 【步骤4】增强定位方法
    print("\n【步骤4】使用增强定位方法...")
    contour_new, rect_new, color_type, vis_dict = locate_license_plate_with_visualization(
        gray, bgr_img, show_steps=True
    )
    print(f"✅ 增强定位完成，检测颜色: {color_type}")
    
    # 【可视化】
    print("\n【步骤5】生成可视化结果...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 原始图
    axes[0, 0].imshow(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("原始图片")
    axes[0, 0].axis('off')
    
    # 颜色掩码
    axes[0, 1].imshow(color_mask, cmap='gray')
    axes[0, 1].set_title(f"颜色掩码 ({primary_color})")
    axes[0, 1].axis('off')
    
    # 颜色检测可视化
    axes[1, 0].imshow(cv2.cvtColor(vis_dict['color_detection'], cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f"找到 {len(candidates)} 个候选区域")
    axes[1, 0].axis('off')
    
    # 最终定位结果
    axes[1, 1].imshow(cv2.cvtColor(vis_dict['final_result'], cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title("增强定位结果")
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('color_detection_demo.png', dpi=100, bbox_inches='tight')
    print("✅ 可视化结果已保存到 color_detection_demo.png")
    
    # 知识点总结
    print("\n" + "=" * 60)
    print("📚 知识点总结")
    print("=" * 60)
    print("""
1. 【色彩空间转换】
   - BGR (OpenCV默认) → HSV (更适合颜色检测)
   - HSV的H(色相)对光照变化不敏感
   
2. 【颜色范围定义】
   - 蓝底车牌: H=[100-130], S=[70-255], V=[50-255]
   - 绿底车牌: H=[35-90], S=[70-255], V=[50-255]
   - 使用cv2.inRange()提取指定颜色范围的像素
   
3. 【形态学操作】
   - MORPH_CLOSE: 闭运算(先膨胀后腐蚀) - 填充内部小孔
   - MORPH_OPEN: 开运算(先腐蚀后膨胀) - 去除小噪点
   
4. 【两阶段定位策略】
   - 阶段1: 快速颜色粗定位 (O(n) 复杂度)
   - 阶段2: 边缘检测精细定位 (在ROI内进行，更快)
   - 优点: 速度快，抗干扰能力强
   
5. 【此方法的改进点】
   ✓ 利用了车牌的先验特征(颜色)
   ✓ 可以区分蓝牌/绿牌(普通/新能源)
   ✓ 对复杂背景的抗干扰能力强
   ✓ 计算速度快(颜色检测很快)
   ✗ 某些特殊光照条件下颜色可能不明显
   
6. 【执行顺序】
   原始流程: 图片 → 伽马增强 → 【传统定位】→ 透视变换 → ...
   改进流程: 图片 → 伽马增强 → 【颜色+边缘定位】→ 透视变换 → ...
   """)

if __name__ == "__main__":
    # 使用之前成功识别的图片进行演示
    test_img = 'data/raw_test_images/ccpd_weather/0224-0_5-222,467_475,541-475,541_229,540_222,467_468,468-0_0_4_31_5_31_33-88-24.jpg'
    demo_color_detection(test_img)
