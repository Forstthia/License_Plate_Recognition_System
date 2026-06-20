import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from src import image_processor as ip
from src import char_segmenter as cs
from src.feature_extractor import extract_lbp
from src.bayes_classifier import GaussianNaiveBayes

def put_chinese_watermark(img, text, position=(10, 10), font_size=20):
    """解决 OpenCV 无法打印中文水印的问题"""
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    # 尝试多个可能的字体路径
    font_paths = [
        "simhei.ttf",
        "C:\\Windows\\Fonts\\simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc"
    ]
    font = None
    for font_path in font_paths:
        try:
            font = ImageFont.truetype(font_path, font_size, encoding="utf-8")
            break
        except:
            continue
    # 如果没有找到字体，使用默认字体
    if font is None:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=(0, 255, 0))
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def detect_plate(clf, img_path):
    """检测单张图片的车牌"""
    try:
        raw_img = cv2.imread(img_path)
        if raw_img is None:
            return None, "无法读取图片"
        
        bright_img = ip.apply_gamma_correction(raw_img, gamma=0.5)
        gray = cv2.cvtColor(bright_img, cv2.COLOR_BGR2GRAY)
        
        # --- 定位与几何校正 ---
        contour, rect = ip.locate_license_plate(gray)
        if contour is None:
            return None, "未能定位到车牌"
        
        # 画出绿框展示
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        cv2.drawContours(bright_img, [box], 0, (0, 255, 0), 2)
        
        # 透视拉平与去污
        warped_plate = ip.perspective_transform(bright_img, box)
        cleaned_plate = ip.clean_plate(warped_plate)
        
        # --- 字符分割与识别 ---
        chars = cs.segment_characters(cleaned_plate)
        result_str = ""
        for char_img in chars:
            features = extract_lbp(char_img)
            pred_label = clf.predict(features)
            result_str += pred_label
        
        return result_str if result_str else "未识别到字符", None
    
    except Exception as e:
        return None, str(e)

def batch_detect():
    # --- 初始化模型 ---
    clf = GaussianNaiveBayes()
    model_path = 'models/bayes_gaussian_params.npz'
    if not os.path.exists(model_path):
        print(f"❌ 错误: 找不到模型文件 {model_path}")
        print("请先运行 train_model.py 来训练模型")
        return
    
    clf.load_model(model_path)
    print("✅ 模型加载成功\n")
    
    # --- 搜索所有测试图片 ---
    test_dirs = [
        'data/raw_test_images/ccpd_blur',
        'data/raw_test_images/ccpd_challenge',
        'data/raw_test_images/ccpd_tilt',
        'data/raw_test_images/ccpd_weather',
    ]
    
    results = []
    total_count = 0
    success_count = 0
    
    print("=" * 80)
    print("🚀 开始批量检测车牌...")
    print("=" * 80)
    
    for test_dir in test_dirs:
        if not os.path.isdir(test_dir):
            continue
        
        print(f"\n📂 正在处理目录: {test_dir}")
        print("-" * 80)
        
        img_files = [f for f in os.listdir(test_dir) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        for img_file in img_files[:20]:  # 每个目录最多处理20张
            total_count += 1
            img_path = os.path.join(test_dir, img_file)
            
            result, error = detect_plate(clf, img_path)
            
            if error:
                status = "❌"
                output = f"{error}"
            else:
                status = "✅"
                output = f"识别结果: {result}" if result else "未识别到字符"
                success_count += 1
            
            print(f"{status} {img_file:60s} {output}")
            results.append({
                'file': img_file,
                'path': img_path,
                'result': result,
                'error': error
            })
    
    # --- 打印统计结果 ---
    print("\n" + "=" * 80)
    print("📊 检测统计")
    print("=" * 80)
    print(f"总检测数: {total_count}")
    print(f"成功检测: {success_count}")
    print(f"失败检测: {total_count - success_count}")
    print(f"成功率: {success_count/total_count*100:.1f}%" if total_count > 0 else "无检测")
    
    # --- 保存结果到文件 ---
    output_file = 'detection_results.txt'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("车牌识别批量检测结果\n")
        f.write("=" * 80 + "\n\n")
        
        for res in results:
            f.write(f"文件: {res['file']}\n")
            if res['error']:
                f.write(f"状态: 失败 ({res['error']})\n")
            else:
                f.write(f"状态: 成功\n")
                f.write(f"识别结果: {res['result']}\n")
            f.write("-" * 80 + "\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("统计信息\n")
        f.write("=" * 80 + "\n")
        f.write(f"总检测数: {total_count}\n")
        f.write(f"成功检测: {success_count}\n")
        f.write(f"失败检测: {total_count - success_count}\n")
        f.write(f"成功率: {success_count/total_count*100:.1f}%\n" if total_count > 0 else "无检测\n")
    
    print(f"\n✅ 检测结果已保存至: {output_file}")

if __name__ == "__main__":
    batch_detect()
