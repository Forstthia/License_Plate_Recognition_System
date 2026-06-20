import os

def list_folders_and_counts(base_path):
    if not os.path.exists(base_path):
        print(f"❌ 路径不存在，请检查路径拼写: {base_path}")
        return

    print(f"📂 正在扫描路径: {base_path}\n")
    # 打印表头
    print(f"{'文件夹名称'.ljust(15)} | {'图片数量'}")
    print("-" * 30)

    # 获取所有有效文件夹（自动过滤掉像 .ipynb_checkpoints 这样的隐藏文件）
    folders = [f for f in os.listdir(base_path) 
               if os.path.isdir(os.path.join(base_path, f)) and not f.startswith('.')]

    # 按照字母顺序排序，方便阅读
    folders.sort()

    total_files = 0
    
    for folder in folders:
        folder_path = os.path.join(base_path, folder)
        # 只统计真正的图片文件，过滤掉可能混入的 txt 或说明文件
        files = [f for f in os.listdir(folder_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        count = len(files)
        total_files += count
        
        # 格式化输出对齐
        print(f"{folder.ljust(15)} | {count} 张")

    print("-" * 30)
    print(f"✅ 总计扫描文件夹: {len(folders)} 个")
    print(f"✅ 总计有效图片数: {total_files} 张")
    
    print("\n💡 请将上述输出的列表复制发给你的 AI 助手，以评估训练集质量。")

if __name__ == '__main__':
    # 已经为你填好本地绝对路径，加 r 防止转义字符报错
    dataset_path = r"E:\Code\cvlab\License_Plate_Recognition_System\data\train_chars_dataset"
    list_folders_and_counts(dataset_path)