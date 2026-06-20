import numpy as np
from skimage.feature import local_binary_pattern

# LBP 核心参数 (必须与train_model.py保持一致)
LBP_RADIUS = 1
LBP_N_POINTS = 8 * LBP_RADIUS

def extract_lbp(char_img):
    """(e) 提取 LBP 特征直方图 (59维) - 与train_model.py特征提取方式保持一致"""
    # 使用 uniform 模式，产出 59 维特征向量（固定长度）
    lbp = local_binary_pattern(char_img, LBP_N_POINTS, LBP_RADIUS, method='uniform')
    # uniform模式对于radius=1固定产生59维特征
    hist, _ = np.histogram(lbp.ravel(), bins=59, range=(0, 59))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)  # 归一化方式与train_model.py保持一致
    return hist
