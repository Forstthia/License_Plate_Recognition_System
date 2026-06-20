import os
import cv2
import numpy as np
from src.bayes_classifier import GaussianNaiveBayes
from src.char_segmenter import _normalize_char_image
from src.feature_extractor import extract_lbp

# 使用你刚刚准备好的完美数据集路径
DATASET_PATH = r"E:\Code\cvlab\License_Plate_Recognition_System\data\train_chars_dataset"
# 模型保存路径
MODEL_SAVE_PATH = r"E:\Code\cvlab\License_Plate_Recognition_System\models\bayes_gaussian_params.npz"

IMG_SIZE = (32, 64) # 归一化尺寸
# 人工确认的真实车牌切片更贴近当前 clean_plate + 投影分割输出。
# 通过重复加入等价于提高样本权重，分类器仍保持 GaussianNaiveBayes 不变。
MANUAL_CURRENT_SAMPLE_WEIGHT = 50

def extract_lbp_hist(image):
    """提取单张灰度图像的 LBP 直方图特征"""
    return extract_lbp(image)

def train_and_save_model():
    print("🚀 开始读取数据集并提取 LBP 特征...")
    X_features = []
    Y_labels = []
    
    folders = [f for f in os.listdir(DATASET_PATH) 
               if os.path.isdir(os.path.join(DATASET_PATH, f)) and not f.startswith('.')]
    
    for folder in folders:
        folder_path = os.path.join(DATASET_PATH, folder)
        images = [img for img in os.listdir(folder_path) if img.lower().endswith(('.jpg', '.png'))]
        
        for img_name in images:
            img_path = os.path.join(folder_path, img_name)
            # 1. 严格以灰度图读取
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            
            # 2. 训练阶段与预测阶段保持一致：
            # 普通训练样本先二值化，再标准化为黑底白字的字符图。
            # manual_current_* 是由当前主流程分割并人工确认的真实车牌字符，
            # 已经是黑底白字 32x64，不能再次按白底黑字反向归一化。
            _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if img_name.startswith("manual_current_"):
                img_resized = cv2.resize(binary, IMG_SIZE)
            else:
                img_resized = _normalize_char_image(binary)
            if img_resized is None:
                continue
            
            # 3. 提取特征
            hist = extract_lbp_hist(img_resized)

            # 人工确认的真实车牌切片数量很少，但最贴近当前流程输出。
            # 通过重复加入等价于给这些高质量样本更高权重，分类器仍是高斯朴素贝叶斯。
            sample_weight = MANUAL_CURRENT_SAMPLE_WEIGHT if img_name.startswith("manual_current_") else 1
            for _ in range(sample_weight):
                X_features.append(hist)
                Y_labels.append(folder) # 文件夹名即标签 (如 '0', 'A', 'yue')
            
    print(f"✅ 特征提取完毕！共提取 {len(X_features)} 个样本。")
    
    print("🧠 正在训练高斯朴素贝叶斯模型...")
    bayes_model = GaussianNaiveBayes()
    bayes_model.fit(np.array(X_features), np.array(Y_labels))
    
    # 确保模型目录存在
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    
    # 将训练好的模型保存到硬盘
    bayes_model.save_model(MODEL_SAVE_PATH)
    print(f"🎉 模型训练成功！已保存至: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_and_save_model()
