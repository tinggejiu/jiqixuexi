#!/usr/bin/env python3
"""
UNI + LoRA 5折伪标签集成模型 终极极速推理引擎
特点：
1. 绝对摒弃 TTA，全部采用单次标准前向计算，极致提速。
2. 采用 AMP 混合精度与大 Batch，榨干 GPU 算力。
3. 准确读取最新的 best_fold_X_pseudo_ensemble.pt 权重。
"""

import os
import csv
import torch
import numpy as np
from PIL import Image
import timm
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from collections import Counter

# ==================== 配置 ====================
TEST_DIR = os.path.expanduser("~/test_images/test_shuffled")
OUTPUT_CSV = "2026.csv"   # ✅ 最终结果保存目标
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 无 TTA 显存极度宽裕，直接拉到 128 满血狂飙 (若 OOM 请改回 64)
BATCH_SIZE = 128      
NUM_WORKERS = 4      

CLASS_NAMES = ['Class_0', 'Class_1', 'Class_2', 'Class_3', 'Class_4']
# =============================================

class TestDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.img_names = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

    def __len__(self): return len(self.img_names)
    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        img = Image.open(img_path).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, img_name

def main():
    print(f"🚀 启动【伪标签 5折集成】极速推理引擎 (Batch Size: {BATCH_SIZE})")
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])
    
    if not os.path.exists(TEST_DIR): raise FileNotFoundError(f"找不到测试集：{TEST_DIR}")
    test_dataset = TestDataset(TEST_DIR, transform=test_transform)
    print(f"📂 找到 {len(test_dataset)} 张测试图片！")
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS, 
        pin_memory=True,
        persistent_workers=True if NUM_WORKERS > 0 else False
    )
    
    # 建立全局概率累加矩阵
    total_probabilities = np.zeros((len(test_dataset), len(CLASS_NAMES)))
    
    # 构建模型框架 (需开启 pretrained=True 以加载底座)
    base_model = timm.create_model("hf-hub:MahmoodLab/UNI", pretrained=True, init_values=1e-5, dynamic_img_size=True, num_classes=len(CLASS_NAMES), drop_rate=0.2)
    lora_config = LoraConfig(r=32, lora_alpha=64, target_modules=["qkv"], modules_to_save=["head"])
    model = get_peft_model(base_model, lora_config).to(DEVICE)
    
    for fold in range(1, 6):
        fold_weight_path = f"best_fold_{fold}_pseudo_ensemble.pt"
        if not os.path.exists(fold_weight_path):
            raise FileNotFoundError(f"未找到权重：{fold_weight_path}")
            
        print(f"\n🔮 [Fold {fold}/5] 正在注入参数并极速打分...")
        state_dict = torch.load(fold_weight_path, map_location=DEVICE)
        
        # 安全键名对齐
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("base_model."): new_state_dict[k] = v
            elif k.startswith("model."): new_state_dict[f"base_model.{k}"] = v
            else: new_state_dict[f"base_model.model.{k}"] = v

        load_status = model.load_state_dict(new_state_dict, strict=False)
        missing_critical = [k for k in load_status.missing_keys if "lora" in k.lower() or "head" in k.lower()]
        if missing_critical: raise RuntimeError(f"致命错误：Fold {fold} 权重未能对齐！")
        
        model.eval()
        
        pointer = 0
        with torch.no_grad():
            for imgs, _ in tqdm(test_loader, desc=f"Fold {fold} 推理"):
                imgs = imgs.to(DEVICE)
                
                # 💡 核心加速：纯正向计算 + AMP 混合精度
                with torch.cuda.amp.autocast():
                    logits = model(imgs)
                    probs = torch.softmax(logits, dim=1)
                
                num_imgs = imgs.size(0)
                total_probabilities[pointer : pointer + num_imgs] += probs.float().cpu().numpy()
                pointer += num_imgs

    # 融合 5 折决策
    print("\n🤝 正在融合 5 折决策并生成最终报表...")
    final_pred_idxs = np.argmax(total_probabilities, axis=1)
    
    results = []
    class_counter = Counter()
    filenames = test_dataset.img_names
    
    for filename, pred_idx in zip(filenames, final_pred_idxs):
        pred_class = CLASS_NAMES[pred_idx]
        results.append([filename, pred_class])
        class_counter[pred_class] += 1
        
    print(f"💾 正在将最终结果写入 {OUTPUT_CSV} ...")
    with open(OUTPUT_CSV, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'label'])
        writer.writerows(results)
        
    print("\n" + "="*45)
    print(f"📊 【最终版：伪标签5折集成】类别预测分布报告:")
    for cls_name in CLASS_NAMES:
        count = class_counter[cls_name]
        percentage = (count / len(test_dataset)) * 100
        print(f"  -> {cls_name}: {count} 张 ({percentage:.2f}%)")
    print("="*45)
    print(f"✨ 终极预测彻底完成！大功告成，请收取 {OUTPUT_CSV}")

if __name__ == "__main__":
main()