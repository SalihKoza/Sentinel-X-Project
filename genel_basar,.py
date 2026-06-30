import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os

# ==========================================
# 1. MODEL MİMARİSİ (İSKELET)
# ==========================================
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.conv(x)

class SentinelX(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = ConvBlock(3, 64); self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256); self.pool = nn.MaxPool2d(2)
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(512, 256); self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(256, 128); self.final_refine = ConvBlock(128, 64)
        self.out = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x1, x2):
        e1_1 = self.enc1(x1); e2_1 = self.enc1(x2)
        e1_2 = self.enc2(self.pool(e1_1)); e2_2 = self.enc2(self.pool(e2_1))
        e1_3 = self.enc3(self.pool(e1_2)); e2_3 = self.enc3(self.pool(e2_2))
        bottleneck = torch.cat([e1_3, e2_3], dim=1) 
        d1 = self.up1(bottleneck); d1 = torch.cat([d1, e1_2, e2_2], dim=1); d1 = self.dec1(d1)
        d2 = self.up2(d1); d2 = torch.cat([d2, e1_1, e2_1], dim=1); d2 = self.dec2(d2)
        return self.out(self.final_refine(d2))

# ==========================================
# 2. PARÇA 1: KURTARMA OPERASYONU (DİNAMİK EŞİK)
# ==========================================
def part_1_general_metrics_rescued(model, test_loader, device, threshold=0.35):
    model.eval()
    
    total_tp, total_fp, total_tn, total_fn = 0, 0, 0, 0
    
    print(f"\n🚀 Kurtarma Operasyonu: Karar Eşiği {threshold} Olarak Ayarlandı...")

    with torch.no_grad():
        for i, (img_a, img_b, mask) in enumerate(test_loader):
            img_a, img_b, mask = img_a.to(device), img_b.to(device), mask.to(device)
            
            output = model(img_a, img_b)
            
            # Dinamik eşik değeri kullanımı
            preds = (torch.sigmoid(output) > threshold).float()
            
            total_tp += torch.sum((preds == 1) & (mask == 1)).item()
            total_fp += torch.sum((preds == 1) & (mask == 0)).item()
            total_tn += torch.sum((preds == 0) & (mask == 0)).item()
            total_fn += torch.sum((preds == 0) & (mask == 1)).item()
            
            if i % 50 == 0:
                print(f"📡 Batch {i} tarandı...")

    total_pixels = total_tp + total_tn + total_fp + total_fn
    
    accuracy = (total_tp + total_tn) / total_pixels if total_pixels > 0 else 0
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print("\n" + "="*45)
    print(f"🔥 KURTARILMIŞ BAŞARI ÖZETİ (Eşik: {threshold})")
    print("="*45)
    print(f"   > Genel Doğruluk (Accuracy): %{accuracy*100:.4f}")
    print(f"   > Kesinlik (Precision): %{precision*100:.4f}")
    print(f"   > Duyarlılık (Recall): %{recall*100:.4f}")
    print(f"   > F1-Skoru: %{f1*100:.4f}")
    print("="*45)
    
    return total_tp, total_fp, total_tn, total_fn, accuracy

# ==========================================
# 3. ATEŞLEME BLOĞU VE VERİ YÜKLEYİCİ
# ==========================================
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ Donanım Tespit Edildi: {device}")

    model = SentinelX().to(device)
    weights_path = './weights_final/sentinel_x_epoch8.pth' 
    
    if os.path.exists(weights_path):
        # PyTorch uyarısını engellemek için weights_only=True parametresi eklendi
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        print("✅ Şampiyon ağırlıklar (Epoch 8) başarıyla yüklendi.")
    else:
        print(f"❌ HATA: {weights_path} dosyası bulunamadı!")
        exit()

    print("📦 Test verileri hazırlanıyor (DataLoader)...")
    
    class SentinelTestDataset(Dataset):
        def __init__(self, root_dir):
            self.root_dir = root_dir
            self.images = os.listdir(os.path.join(root_dir, 'A'))
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            img_name = self.images[idx]
            img_a = Image.open(os.path.join(self.root_dir, 'A', img_name)).convert('RGB')
            img_b = Image.open(os.path.join(self.root_dir, 'B', img_name)).convert('RGB')
            mask = Image.open(os.path.join(self.root_dir, 'label', img_name)).convert('L')

            img_a = self.transform(img_a)
            img_b = self.transform(img_b)
            mask = transforms.ToTensor()(mask)

            return img_a, img_b, mask

    test_dir = './SentinelX_Patch/test'
    test_dataset = SentinelTestDataset(test_dir)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    print(f"✅ Toplam {len(test_dataset)} test görüntüsü bulundu.")
    
    # 1. Parçayı Güncellenmiş Fonksiyon İsmiyle Çalıştır!
    tp, fp, tn, fn, acc = part_1_general_metrics_rescued(model, test_loader, device, threshold=0.35)