import os
import cv2
import random
import numpy as np

def augment_minority_classes(base_path, target_count=150):
    print("🚀 开始执行数据增强 (长尾救援计划)...\n")
    
    # 获取所有非隐藏文件夹
    folders = [f for f in os.listdir(base_path) 
               if os.path.isdir(os.path.join(base_path, f)) and not f.startswith('.')]
    
    augmented_total = 0
    
    for folder in folders:
        folder_path = os.path.join(base_path, folder)
        images = [img for img in os.listdir(folder_path) if img.lower().endswith(('.jpg', '.png', '.bmp'))]
        current_count = len(images)
        
        # 如果数量已经达标，直接跳过
        if current_count >= target_count:
            continue
            
        print(f"⚠️ 发现弱势类别 '{folder}' (仅 {current_count} 张)，正在扩充至 {target_count} 张...")
        
        # 需要补充的数量
        needed = target_count - current_count
        
        for i in range(needed):
            # 随机挑选一张该类别的现有图片进行变换
            src_img_name = random.choice(images)
            src_img_path = os.path.join(folder_path, src_img_name)
            
            # 读取灰度图
            img = cv2.imread(src_img_path, cv2.IMREAD_GRAYSCALE)
            if img is None: continue
                
            h, w = img.shape
            center = (w // 2, h // 2)
            
            # 1. 随机微小旋转 (-5度 到 5度)
            angle = random.uniform(-5, 5)
            # 2. 随机微小缩放 (0.95 到 1.05)
            scale = random.uniform(0.95, 1.05)
            
            # 获取仿射变换矩阵
            M = cv2.getRotationMatrix2D(center, angle, scale)
            
            # 执行仿射变换，空余部分用纯黑色(0)填充，保持黑底白字特性
            aug_img = cv2.warpAffine(img, M, (w, h), borderValue=0)
            
            # 保存新生成的图片
            new_img_name = f"aug_{i}_{src_img_name}"
            new_img_path = os.path.join(folder_path, new_img_name)
            cv2.imwrite(new_img_path, aug_img)
            
        augmented_total += needed
        print(f"   ✅ '{folder}' 扩充完毕！")

    print("\n==================================")
    print(f"🎉 救援大成功！共计凭空生成了 {augmented_total} 张增强图片！")
    print("现在你的数据集类别已经极其均衡，可以放心送去训练贝叶斯分类器了！")

if __name__ == '__main__':
    dataset_path = r"E:\Code\cvlab\License_Plate_Recognition_System\data\train_chars_dataset"
    augment_minority_classes(dataset_path, target_count=150)
    print("\n提示: 增强后的图片会保存在各类别文件夹中，名称以 'aug_' 开头。")