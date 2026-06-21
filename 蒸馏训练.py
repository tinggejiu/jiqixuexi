import osimport torchimport torch.nn as nnimport torch.nn.functional as Fimport numpy as npimport pandas as pdfrom PIL import Imageimport timmfrom torchvision import transformsfrom torch.utils.data import Dataset, DataLoaderfrom peft import LoraConfig, get_peft_modelfrom tqdm import tqdm
# ==================== 配置 ====================
DATA_ROOT = "/home/jovyan/fewshot_project/data/train_few_shot"
TEST_DIR = os.path.expanduser("~/test_images/test_shuffled")
PSEUDO_CSV = "balanced_pseudo_top50.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 32      
EPOCHS = 20          # 蒸馏收敛极快，20轮足够
LR = 3e-4            
TEMPERATURE = 3.0    # 🚨 蒸馏温度：数值越大，软标签的分布越平滑，学生学到的细节越多
ALPHA = 0.5          # 🚨 混合比例：0.5表示一半听老师的软标签，一半听真实的硬标签

CLASS_NAMES = ['Class_0', 'Class_1', 'Class_2', 'Class_3', 'Class_4']# =============================================
# 基础数据集class PathoDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths, self.labels, self.transform = paths, labels, transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, self.labels[idx]
# 蒸馏专用数据集（同时返回硬标签和软标签）class DistillDataset(Dataset):
    def __init__(self, paths, hard_labels, teacher_logits, transform=None):
        self.paths = paths
        self.hard_labels = hard_labels
        self.teacher_logits = teacher_logits
        self.transform = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, self.hard_labels[idx], torch.tensor(self.teacher_logits[idx], dtype=torch.float32)
def load_data():
    class_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    paths, labels = [], []
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(DATA_ROOT, cls)
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                paths.append(os.path.join(cls_dir, fname))
                labels.append(class_to_idx[cls])
                
    df = pd.read_csv(PSEUDO_CSV)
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
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    return train_transform, val_transform
def create_model():
    base_model = timm.create_model("hf-hub:MahmoodLab/UNI", pretrained=True, init_values=1e-5, dynamic_img_size=True, num_classes=len(CLASS_NAMES), drop_rate=0.2)
    lora_config = LoraConfig(r=32, lora_alpha=64, target_modules=["qkv"], modules_to_save=["head"])
    return get_peft_model(base_model, lora_config).to(DEVICE)
def main():
    print(f"🚀 启动【知识蒸馏】引擎！把 5折功力压缩成 1颗金丹...")
    all_paths, all_labels = load_data()
    train_transform, val_transform = get_transforms()
    
    # ---------------- 阶段一：提取老师的智慧 (Teacher Inference) ----------------
    print(f"\n🧠 [阶段一] 开始请 5 位老师提取 {len(all_paths)} 张图的特征...")
    teacher_loader = DataLoader(PathoDataset(all_paths, all_labels, val_transform), batch_size=64, shuffle=False, num_workers=4)
    
    ensemble_logits = np.zeros((len(all_paths), len(CLASS_NAMES)))
    
    teacher_model = create_model()
    for fold in range(1, 6):
        # 🚨 确保这里读取的是你稳定跑出 0.6715 的那一版模型！
        weight_path = f"best_fold_{fold}_pseudo_ensemble.pt" 
        print(f"  -> 正在加载老师 {fold}: {weight_path}")
        
        state_dict = torch.load(weight_path, map_location=DEVICE)
        new_state_dict = {k.replace("base_model.model.", "base_model.").replace("model.", "base_model.") if not k.startswith("base_model.") else k: v for k, v in state_dict.items()}
        teacher_model.load_state_dict(new_state_dict, strict=False)
        teacher_model.eval()
        
        pointer = 0
        with torch.no_grad():
            for imgs, _ in tqdm(teacher_loader, leave=False):
                imgs = imgs.to(DEVICE)
                with torch.cuda.amp.autocast():
                    logits = teacher_model(imgs)
                num_imgs = imgs.size(0)
                ensemble_logits[pointer : pointer + num_imgs] += logits.cpu().numpy()
                pointer += num_imgs
                
    # 取 5 位老师的 Logits 平均值
    avg_teacher_logits = ensemble_logits / 5.0
    print("✅ 老师们的共识提取完毕！释放老师模型显存。")
    del teacher_model
    torch.cuda.empty_cache()

    # ---------------- 阶段二：学生苦读 (Student Training) ----------------
    print("\n👶 [阶段二] 构建全新的学生模型并开始蒸馏训练...")
    distill_dataset = DistillDataset(all_paths, all_labels, avg_teacher_logits, train_transform)
    student_loader = DataLoader(distill_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    
    student_model = create_model()
    optimizer = torch.optim.AdamW(student_model.parameters(), lr=LR, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    # 定义双轨损失
    criterion_ce = nn.CrossEntropyLoss(label_smoothing=0.1) # 针对硬标签
    criterion_kl = nn.KLDivLoss(reduction='batchmean')      # 针对软标签 (老师的智慧)
    
    best_loss = float('inf')
    save_path = "distilled_student_model.pt"
    
    for epoch in range(EPOCHS):
        student_model.train()
        total_loss, total_ce, total_kl = 0.0, 0.0, 0.0
        
        for imgs, hard_labels, teacher_logits in student_loader:
            imgs, hard_labels, teacher_logits = imgs.to(DEVICE), hard_labels.to(DEVICE), teacher_logits.to(DEVICE)
            
            optimizer.zero_grad()
            student_logits = student_model(imgs)
            
            # 1. 硬标签损失 (Cross Entropy)
            loss_ce = criterion_ce(student_logits, hard_labels)
            
            # 2. 软标签损失 (KL Divergence)
            # 温度缩放，让概率分布平滑
            student_log_probs = F.log_softmax(student_logits / TEMPERATURE, dim=1)
            teacher_probs = F.softmax(teacher_logits / TEMPERATURE, dim=1)
            # KL散度公式必须乘以 T^2 以保证梯度量级一致
            loss_kl = criterion_kl(student_log_probs, teacher_probs) * (TEMPERATURE ** 2)
            
            # 3. 最终混合损失
            loss = (ALPHA * loss_ce) + ((1.0 - ALPHA) * loss_kl)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * imgs.size(0)
            total_ce += loss_ce.item() * imgs.size(0)
            total_kl += loss_kl.item() * imgs.size(0)
            
        scheduler.step()
        n = len(student_loader.dataset)
        avg_loss = total_loss / n
        
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] Loss: {avg_loss:.4f} | CE: {total_ce/n:.4f} | KL: {total_kl/n:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(student_model.state_dict(), save_path)
            
    print("\n" + "="*50)
    print(f"✨ 蒸馏大功告成！你拥有了一个融合 5折功力的终极单模型！")
    print(f"💾 学生模型已保存至: {save_path}")
    print("="*50)
if __name__ == "__main__":
    main()