import os
import random
import shutil

def undersample_dataset(base_path, max_limit=400):
    print(f"✂️ 开始执行欠采样 (上限设定为: {max_limit} 张)...\n")
    
    # 在同级目录下创建一个备份文件夹，用来存放多余的图片
    parent_dir = os.path.dirname(base_path)
    backup_path = os.path.join(parent_dir, "excess_data_backup")
    if not os.path.exists(backup_path):
        os.makedirs(backup_path)
    
    folders = [f for f in os.listdir(base_path) 
               if os.path.isdir(os.path.join(base_path, f)) and not f.startswith('.')]
    
    total_moved = 0
    
    for folder in folders:
        folder_path = os.path.join(base_path, folder)
        images = [img for img in os.listdir(folder_path) if img.lower().endswith(('.jpg', '.png', '.bmp'))]
        
        current_count = len(images)
        
        if current_count > max_limit:
            # 需要移走的数量
            excess_count = current_count - max_limit
            print(f"📉 类别 '{folder}' 有 {current_count} 张，正在随机移走超出的 {excess_count} 张...")
            
            # 为这个类别在备份区建个专属文件夹
            folder_backup_path = os.path.join(backup_path, folder)
            if not os.path.exists(folder_backup_path):
                os.makedirs(folder_backup_path)
            
            # 随机挑选多余的图片
            images_to_move = random.sample(images, excess_count)
            
            for img_name in images_to_move:
                src = os.path.join(folder_path, img_name)
                dst = os.path.join(folder_backup_path, img_name)
                shutil.move(src, dst) # 执行移动
                
            total_moved += excess_count
            
    print("\n==================================")
    print(f"🎉 欠采样完成！共计将 {total_moved} 张多余图片移至: {backup_path}")
    print("现在你的训练集是一份毫无瑕疵的完美数据了！")

if __name__ == '__main__':
    dataset_path = r"E:\Code\cvlab\License_Plate_Recognition_System\data\train_chars_dataset"
    # 执行削峰，保留最多 400 张
    undersample_dataset(dataset_path, max_limit=400)
    print("\n提示: 如需恢复被移走的图片，可从 excess_data_backup 文件夹中复制回来。")