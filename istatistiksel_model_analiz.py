import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import math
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
# 2. ATOMİK ANALİZ FONKSİYONU
# ==========================================
def atomic_phase_1(model, test_loader, device):
    model.eval()
    running_mse = 0.0
    running_mae = 0.0
    total_pixels = 0
    
    print("🚀 Sentinel-X: Analiz motoru ateşlendi...")

    with torch.no_grad():
        for i, (img_a, img_b, mask) in enumerate(test_loader):
            img_a, img_b, mask = img_a.to(device), img_b.to(device), mask.to(device)
            
            output = model(img_a, img_b)
            probs = torch.sigmoid(output)
            
            # Hata Hesaplama
            running_mse += torch.sum((probs - mask) ** 2).item()
            running_mae += torch.sum(torch.abs(probs - mask)).item()
            total_pixels += mask.numel()
            
            if i % 10 == 0: 
                print(f"📡 Batch {i} işleniyor... (Toplam Piksel: {total_pixels})")

    final_mse = running_mse / total_pixels
    final_rmse = math.sqrt(final_mse)
    final_mae = running_mae / total_pixels

    print("\n" + "="*30)
    print("📊 SENTINEL-X ANALİZ SONUÇLARI")
    print("="*30)
    print(f"🔹 MSE: {final_mse:.6f}")
    print(f"🔹 RMSE: {final_rmse:.6f}")
    print(f"🔹 MAE: {final_mae:.6f}")
    print("="*30)

# ==========================================
# 3. ATEŞLEME BLOĞU VE VERİ YÜKLEYİCİ
# ==========================================
if __name__ == "__main__":
    from torchvision import transforms
    from PIL import Image
    from torch.utils.data import Dataset
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ Donanım Tespit Edildi: {device}")

    # Modeli iskeletiyle oluştur ve ekran kartına yolla
    model = SentinelX().to(device)
    weights_path = './weights_final/sentinel_x_epoch8.pth' 
    
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print("✅ Şampiyon ağırlıklar (Epoch 8) başarıyla yüklendi.")
    else:
        print(f"❌ HATA: {weights_path} dosyası bulunamadı!")
        exit()

    # --- EKSİK OLAN PARÇA (TEST LOADER) EKLENDİ ---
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
            mask = transforms.ToTensor()(mask) # Maskeyi 0-1 arası Tensöre çevirir

            return img_a, img_b, mask

    # Klasör yolumuz
    test_dir = './SentinelX_Patch/test'
    
    # Kamyonu (DataLoader) inşa ediyoruz. Batch size 16, RTX 4060 için uygundur.
    test_dataset = SentinelTestDataset(test_dir)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    print(f"✅ Toplam {len(test_dataset)} test görüntüsü bulundu.")
    
    # Ve nihayet analizi başlatıyoruz!
    atomic_phase_1(model, test_loader, device)