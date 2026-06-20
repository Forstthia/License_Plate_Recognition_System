import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from src import image_processor as ip
from src import char_segmenter as cs

def debug_segmentation(img_path):
    """显示字符分割的中间过程"""
    raw_img = cv2.imread(img_path)
    if raw_img is None:
        print(f"❌ 无法读取图片: {img_path}")
        return
    
    print(f"🔍 调试: {os.path.basename(img_path)}")
    
    # 步骤 1: 伽马增强
    bright_img = ip.apply_gamma_correction(raw_img, gamma=0.5)
    gray = cv2.cvtColor(bright_img, cv2.COLOR_BGR2GRAY)
    
    # 步骤 2: 定位车牌
    contour, rect = ip.locate_license_plate(gray)
    if contour is None:
        print("❌ 未能定位到车牌")
        return
    
    box = cv2.boxPoints(rect)
    box = np.int32(box)
    
    # 步骤 3: 透视变换
    warped_plate = ip.perspective_transform(bright_img, box)
    
    # 步骤 4: 清理车牌（二值化）
    cleaned_plate = ip.clean_plate(warped_plate)
    
    # 步骤 5: 分析投影
    projection = np.sum(cleaned_plate, axis=0)
    threshold = np.max(projection) * 0.15
    
    print(f"投影最大值: {np.max(projection):.0f}")
    print(f"投影阈值 (15%): {threshold:.0f}")
    
    # 找字符区域
    char_regions = []
    in_char = False
    start_idx = 0
    
    for i, val in enumerate(projection):
        if val > threshold and not in_char:
            in_char = True
            start_idx = i
        elif val <= threshold and in_char:
            in_char = False
            if i - start_idx > 12:
                char_regions.append((start_idx, i))
    
    print(f"分割出的字符数: {len(char_regions)}")
    if len(char_regions) > 0:
        print(f"字符宽度: {[end-start for start,end in char_regions]}")
    
    # 绘制结果
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    
    # 1. 原始车牌
    axes[0, 0].imshow(cv2.cvtColor(warped_plate, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("原始车牌")
    axes[0, 0].axis('off')
    
    # 2. 二值化后
    axes[0, 1].imshow(cleaned_plate, cmap='gray')
    axes[0, 1].set_title("二值化后")
    axes[0, 1].axis('off')
    
    # 3. 投影直方图
    axes[1, 0].plot(projection)
    axes[1, 0].axhline(y=threshold, color='r', linestyle='--', label=f'阈值={threshold:.0f}')
    for start, end in char_regions:
        axes[1, 0].axvline(x=start, color='g', alpha=0.5)
        axes[1, 0].axvline(x=end, color='g', alpha=0.5)
    axes[1, 0].set_title("垂直投影 + 分割线")
    axes[1, 0].legend()
    
    # 4. 分割出的字符
    ax = axes[1, 1]
    if len(char_regions) > 0:
        for idx, (start, end) in enumerate(char_regions[:7]):
            char_img = cleaned_plate[:, start:end]
            ax.imshow(char_img, cmap='gray', aspect='auto', 
                     extent=[start, end, 0, 1], alpha=0.7)
        ax.set_xlim(0, cleaned_plate.shape[1])
        ax.set_ylim(0, 1)
        ax.set_title(f"分割的 {len(char_regions)} 个字符")
    else:
        ax.text(0.5, 0.5, "无字符分割", ha='center', va='center')
        ax.set_title("字符分割失败")
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('debug_segmentation.png', dpi=100, bbox_inches='tight')
    print("✅ 调试图已保存到 debug_segmentation.png")
    # 注释掉plt.show()避免卡住

if __name__ == "__main__":
    # 选择一个能成功定位的图片
    test_img = 'data/raw_test_images/ccpd_weather/0224-0_5-222,467_475,541-475,541_229,540_222,467_468,468-0_0_4_31_5_31_33-88-24.jpg'
    debug_segmentation(test_img)
