import os
import cv2
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# 这里填你下载的数据集根目录（比如 EasyPR 的 chars 文件夹）
DATASET_PATH = r"E:\Code\cvlab\License_Plate_Recognition_System\data\train_chars_dataset" 

def inspect_dataset(dataset_path):
    print("🚀 开始对数据集进行体检...\n")
    
    class_counts = {}
    shape_counter = Counter()
    channel_issues = 0
    sample_images = []
    
    # 1. 遍历文件夹
    classes = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    
    for cls in classes:
        cls_dir = os.path.join(dataset_path, cls)
        img_names = os.listdir(cls_dir)
        class_counts[cls] = len(img_names)
        
        # 随机抽取 2 张图片用于后续可视化
        if len(img_names) > 0:
            samples = random.sample(img_names, min(2, len(img_names)))
            for name in samples:
                sample_images.append((cls, os.path.join(cls_dir, name)))
                
        # 抽样检查前 10 张图片的物理属性
        for img_name in img_names[:10]:
            img_path = os.path.join(cls_dir, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED) # 不改变通道读取
            if img is None: continue
            
            # 记录形状
            shape_counter[img.shape] += 1
            # 检查通道 (如果是3维数组说明是彩图)
            if len(img.shape) > 2:
                channel_issues += 1

    # 2. 打印体检报告
    print("============== 📊 数据整体分布 ==============")
    print(f"检测到类别总数: {len(classes)} 类")
    total_imgs = sum(class_counts.values())
    print(f"图片总数量: {total_imgs} 张")
    
    # 找出最多和最少的类
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    print(f"样本最多的类: '{sorted_classes[0][0]}' ({sorted_classes[0][1]} 张)")
    print(f"样本最少的类: '{sorted_classes[-1][0]}' ({sorted_classes[-1][1]} 张)")
    if sorted_classes[0][1] / (sorted_classes[-1][1] + 1e-5) > 10:
        print("⚠️ 警告: 数据存在严重的类别不平衡！建议对小类别进行数据增强。")
        
    print("\n============== 📐 物理形态检查 ==============")
    print(f"前 10 张抽样图片的尺寸分布: {dict(shape_counter)}")
    if len(shape_counter) > 1:
        print("⚠️ 警告: 图片尺寸不统一！在输入 LBP 之前务必使用 cv2.resize 归一化。")
    if channel_issues > 0:
        print("⚠️ 警告: 发现多通道图片！请确保使用 cv2.IMREAD_GRAYSCALE 读取。")
    else:
        print("✅ 通道检查通过，全为单通道图像。")

    # 3. 视觉抽样排雷 (画一个 4x4 的网格)
    print("\n============== 👁️ 肉眼排雷展示 ==============")
    print("正在生成可视化网格，请务必确认图片是否为【黑底白字】！")
    
    plt.rcParams['font.sans-serif'] = ['SimHei'] # 防止中文标签乱码
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    random.shuffle(sample_images)
    
    for i, ax in enumerate(axes.flat):
        if i < len(sample_images):
            cls_name, img_path = sample_images[i]
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            ax.imshow(img, cmap='gray')
            ax.set_title(f"Label: {cls_name}")
            ax.axis('off')
            
    plt.tight_layout()
    plt.show()

# 运行体检
inspect_dataset(DATASET_PATH)