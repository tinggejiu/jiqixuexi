#!/usr/bin/env python3
"""
UNI 病理专用 ViT-L，5折模型伪标签混合集成训练版 (防覆盖、防泄露极速版)
特点：
1. 严格隔离：5折交叉验证仅在真标签上切分，验证集100%纯净。
2. 零泄露：从UNI基准权重全新初始化，拒绝旧模型权重污染。
3. 安全保存：采用全新命名，绝不覆盖原有的单模或旧集成权重。
"""

import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
import timm
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from peft import LoraConfig, get_peft_model

# ==================== 配置 ====================
DATA_ROOT = "/home/jovyan/fewshot_project/data/train_few_shot"   # 包含你补充完真图的目录
TEST_DIR = os.path.expanduser("~/test_images/test_shuffled")     # 伪标签图片所在的测试集目录
PSEUDO_CSV = "balanced_pseudo_top50.csv"                         # 上一步生成的绝对均衡伪标签表

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_SEED = 42
N_SPLITS = 5

# 继承你试过成功的全套黄金参数
BATCH_SIZE = 8       
EPOCHS = 35          
LR_HEAD = 1e-3       
LR_LORA = 2e-4       
LORA_RANK = 32       
# =============================================

class PathoDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, self.labels[idx]

def load_true_data():
    """纯净加载权威真标签数据"""
    class_names = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    paths, labels = [], []
    for cls in class_names:
        cls_dir = os.path.join(DATA_ROOT, cls)
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                paths.append(os.path.join(cls_dir, fname))
                labels.append(class_to_idx[cls])
    return np.array(paths), np.array(labels), class_names, class_to_idx

def load_pseudo_data(class_to_idx):
    """加载筛选出来的Top-50绝对均衡伪标签"""
    if not os.path.exists(PSEUDO_CSV):
        raise FileNotFoundError(f"❌ 找不到伪标签文件 {PSEUDO_CSV}，请先运行 get_balanced_pseudo.py")
    df = pd.read_csv(PSEUDO_CSV)
    paths, labels = [], []
    for _, row in df.iterrows():
        paths.append(os.path.join(TEST_DIR, row['filename']))
        labels.append(class_to_idx[row['label']])
    return np.array(paths), np.array(labels)

def get_transforms():
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),  
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),    
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    return train_transform, val_transform

def create_lora_model(num_classes):
    # 🚨 从标准的 UNI 基础权重全新初始化，不加载任何单模微调权重，防止交叉验证产生数据泄露
    base_model = timm.create_model("hf-hub:MahmoodLab/UNI", pretrained=True, init_values=1e-5, dynamic_img_size=True, num_classes=num_classes, drop_rate=0.2)
    lora_config = LoraConfig(r=LORA_RANK, lora_alpha=LORA_RANK * 2, target_modules=["qkv"], lora_dropout=0.1, bias="none", modules_to_save=["head"])
    return get_peft_model(base_model, lora_config)

def main():
    print(f"Using device: {DEVICE}")
    
    # 1. 分流加载真标签与伪标签
    true_paths, true_labels, class_names, class_to_idx = load_true_data()
    pseudo_paths, pseudo_labels = load_pseudo_data(class_to_idx)
    
    print(f"📂 基础真标签库: {len(true_paths)} 张")
    print(f"📂 均衡伪标签燃料: {len(pseudo_paths)} 张")
    
    train_transform, val_transform = get_transforms()
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    fold_f1_scores = []
    print("\n=== 🚀 UNI + LoRA 伪标签五折集成训练启动 ===")
    
    # 2. 核心逻辑：只在真标签数据上划分子集，确保验证集绝对纯净
    for fold, (train_idx, val_idx) in enumerate(skf.split(true_paths, true_labels)):
        print(f"\n--- Fold {fold + 1}/{N_SPLITS} ---")
        
        # 当前折的训练集 = 100%纯净的真训练数据 + 全量绝对均衡的伪标签数据
        fold_train_paths = np.concatenate([true_paths[train_idx], pseudo_paths])
        fold_train_labels = np.concatenate([true_labels[train_idx], pseudo_labels])
        
        # 当前折的验证集 = 严格只有当前折的真验证数据 (坚决不混入任何伪标签)
        fold_val_paths = true_paths[val_idx]
        fold_val_labels = true_labels[val_idx]
        
        print(f"   -> 训练就绪: 混合训练集 = {len(fold_train_paths)} 张 | 纯净验证集 = {len(fold_val_paths)} 张")
        
        train_dataset = PathoDataset(fold_train_paths, fold_train_labels, transform=train_transform)
        val_dataset = PathoDataset(fold_val_paths, fold_val_labels, transform=val_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        
        # 从原始基础权重全新初始化
        model = create_lora_model(num_classes=len(class_names)).to(DEVICE)
        
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and "head" in n]
        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "head" not in n]
        
        optimizer = torch.optim.AdamW([{"params": lora_params, "lr": LR_LORA}, {"params": head_params, "lr": LR_HEAD}], weight_decay=0.08)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
        
        best_fold_f1 = 0.0
        # ✅ 使用全新命名：_pseudo_ensemble.pt，与之前的权重彻底隔离
        fold_model_path = f"best_fold_{fold + 1}_pseudo_ensemble.pt"
        
        for epoch in range(EPOCHS):
            model.train()
            train_loss = 0.0
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(imgs), labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * imgs.size(0)
            train_loss /= len(train_loader.dataset)
            
            # 严格前向计算验证 (已剔除慢速且不稳定的TTA)
            model.eval()
            all_preds, all_labels = [], []
            val_loss = 0.0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                    outputs = model(imgs)
                    val_loss += criterion(outputs, labels).item() * imgs.size(0)
                    all_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
            
            val_loss /= len(val_loader.dataset)
            val_f1 = f1_score(all_labels, all_preds, average='macro')
            val_bacc = balanced_accuracy_score(all_labels, all_preds) # 监控平衡准确率
            
            if val_f1 > best_fold_f1:
                best_fold_f1 = val_f1
                torch.save(model.state_dict(), fold_model_path)
                print(f"🌟 Fold {fold + 1} 刷新最高！已保存 -> {fold_model_path} (F1: {val_f1:.4f} | BAcc: {val_bacc:.4f})")
            
            scheduler.step()
            if (epoch + 1) % 5 == 0 or epoch == EPOCHS - 1:
                print(f"Epoch [{epoch+1}/{EPOCHS}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val F1: {val_f1:.4f} | Val BAcc: {val_bacc:.4f}")
                
        print(f"-> Fold {fold + 1} 最佳纯净验证集 F1: {best_fold_f1:.4f}")
        fold_f1_scores.append(best_fold_f1)
        
        del model, optimizer, scheduler, train_loader, val_loader
        torch.cuda.empty_cache()

    print("\n" + "="*50)
    print(f"🏁 5折伪标签混合集成模型炼制完毕！")
    print(f"平均单折估分 (Macro F1): {np.mean(fold_f1_scores):.4f}")
    print("="*50)

if __name__ == "__main__": main()