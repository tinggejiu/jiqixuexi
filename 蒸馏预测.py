
import osimport csvimport torchimport numpy as npfrom PIL import Imageimport timmfrom torchvision import transformsfrom torch.utils.data import Dataset, DataLoaderfrom peft import LoraConfig, get_peft_modelfrom tqdm import tqdmfrom collections import Counter
# ==================== 配置 ====================
TEST_DIR = os.path.expanduser("~/test_images/test_shuffled")# 🚨 准确读取你刚刚炼出的蒸馏金丹权重
WEIGHT_PATH = "distilled_student_model.pt"  # 🚨 全新命名，绝对不覆盖旧版本
OUTPUT_CSV = "2026_distilled_final.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128     # 单模前向无压力，直接拉满
NUM_WORKERS = 4      

CLASS_NAMES = ['Class_0', 'Class_1', 'Class_2', 'Class_3', 'Class_4']# =============================================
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
    print(f"🚀 启动【蒸馏单模】极速预测引擎！")
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])
    
    if not os.path.exists(TEST_DIR): raise FileNotFoundError(f"找不到测试集：{TEST_DIR}")
    if not os.path.exists(WEIGHT_PATH): raise FileNotFoundError(f"找不到蒸馏权重：{WEIGHT_PATH}，请先运行 distill_ensemble.py")
    
    test_dataset = TestDataset(TEST_DIR, transform=test_transform)
    test_loader = DataLoader(
        test_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS, 
        pin_memory=True
    )
    
    base_model = timm.create_model("hf-hub:MahmoodLab/UNI", pretrained=True, init_values=1e-5, dynamic_img_size=True, num_classes=len(CLASS_NAMES), drop_rate=0.2)
    lora_config = LoraConfig(r=32, lora_alpha=64, target_modules=["qkv"], modules_to_save=["head"])
    model = get_peft_model(base_model, lora_config).to(DEVICE)
    
    print(f"🔄 正在注入知识蒸馏的终极结晶: {WEIGHT_PATH} ...")
    state_dict = torch.load(WEIGHT_PATH, map_location=DEVICE)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("base_model."): new_state_dict[k] = v
        elif k.startswith("model."): new_state_dict[f"base_model.{k}"] = v
        else: new_state_dict[f"base_model.model.{k}"] = v
    model.load_state_dict(new_state_dict, strict=False)
    
    model.eval()
    
    results = []
    class_counter = Counter()
    
    print("🔮 开始横扫 6 万张测试集...")
    with torch.no_grad():
        for imgs, img_names in tqdm(test_loader, desc="蒸馏单模推理中"):
            imgs = imgs.to(DEVICE)
            with torch.cuda.amp.autocast():
                logits = model(imgs)
                probs = torch.softmax(logits, dim=1)
            
            confidences, pred_idxs = torch.max(probs, dim=1)
            confidences = confidences.cpu().numpy()
            pred_idxs = pred_idxs.cpu().numpy()
            
            for name, pred_idx, conf in zip(img_names, pred_idxs, confidences):
                pred_class = CLASS_NAMES[pred_idx]
                results.append([name, pred_class, f"{conf:.4f}"])
                class_counter[pred_class] += 1

    print(f"💾 正在写入最终报表: {OUTPUT_CSV} ...")
    with open(OUTPUT_CSV, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'label', 'confidence'])
        writer.writerows(results)
        
    print("\n" + "="*50)
    print(f"📊 【蒸馏单模】类别预测分布报告:")
    for cls_name in CLASS_NAMES:
        count = class_counter[cls_name]
        percentage = (count / len(test_dataset)) * 100
        print(f"  -> {cls_name}: {count} 张 ({percentage:.2f}%)")
    print("="*50)
    print(f"✨ 大功告成！集成级的智慧已浓缩在 {OUTPUT_CSV} 中。")
if __name__ == "__main__":
    main()
