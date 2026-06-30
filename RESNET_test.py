import os
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

print("--- ⚖️ SENTINEL-X: NİHAİ MAHŞER GÜNÜ TESTİ BAŞLIYOR ---")

# ==========================================
# 1. VERİ YÜKLEYİCİSİ (SADECE TEST)
# ==========================================
DATA_DIR = "./SentinelX_Patch"

class SentinelResNetDataset(Dataset):
    def __init__(self, split_name):
        self.dir_A = os.path.join(DATA_DIR, split_name, 'A')
        self.dir_B = os.path.join(DATA_DIR, split_name, 'B')
        self.dir_label = os.path.join(DATA_DIR, split_name, 'label')
        
        self.images = [f for f in os.listdir(self.dir_A) if f.endswith(('.png', '.jpg'))]
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        image_A = Image.open(os.path.join(self.dir_A, img_name)).convert("RGB")
        image_B = Image.open(os.path.join(self.dir_B, img_name)).convert("RGB")
        mask = Image.open(os.path.join(self.dir_label, img_name)).convert("L")
        
        image_A = self.transform(image_A)
        image_B = self.transform(image_B)
        mask = transforms.ToTensor()(mask)
        mask = (mask > 0.5).float()
        return image_A, image_B, mask

test_dataset = SentinelResNetDataset('test')
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

# ==========================================
# 2. SİYAM RESNET-34 MİMARİSİ
# ==========================================
class SiameseResNet34UNet(nn.Module):
    def __init__(self):
        super(SiameseResNet34UNet, self).__init__()
        resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu) 
        self.maxpool = resnet.maxpool 
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4

        self.upconv4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv4 = self._conv_block(512, 256)
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv3 = self._conv_block(256, 128)
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv2 = self._conv_block(128, 64)
        self.upconv1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.conv1 = self._conv_block(128, 64)
        self.final_conv = nn.ConvTranspose2d(64, 1, kernel_size=2, stride=2)

    def _conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True)
        )

    def forward_once(self, x):
        e0 = self.encoder0(x)
        e1 = self.encoder1(self.maxpool(e0)) 
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        return e0, e1, e2, e3, e4

    def forward(self, t1, t2):
        t1_e0, t1_e1, t1_e2, t1_e3, t1_e4 = self.forward_once(t1)
        t2_e0, t2_e1, t2_e2, t2_e3, t2_e4 = self.forward_once(t2)
        d0 = torch.abs(t1_e0 - t2_e0)
        d1 = torch.abs(t1_e1 - t2_e1)
        d2 = torch.abs(t1_e2 - t2_e2)
        d3 = torch.abs(t1_e3 - t2_e3)
        d4 = torch.abs(t1_e4 - t2_e4)
        u4 = self.conv4(torch.cat([self.upconv4(d4), d3], dim=1))
        u3 = self.conv3(torch.cat([self.upconv3(u4), d2], dim=1))
        u2 = self.conv2(torch.cat([self.upconv2(u3), d1], dim=1))
        u1 = self.conv1(torch.cat([self.upconv1(u2), d0], dim=1)) 
        return self.final_conv(u1)

# ==========================================
# 3. SİLAHLANMA VE ATEŞLEME
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiameseResNet34UNet().to(device)
    
    # 🎯 KASADAKİ EN İYİ SİLAHI YÜKLÜYORUZ
    weights_path = "./weights_resnet/resnet34_epoch_10_valloss_0.5620.pth"
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    
    print(f"📦 Test Edilecek Görüntü Sayısı: {len(test_dataset)}")
    print("🚀 Nükleer Başlık + Çapraz Ateş + Susturucu Devrede. Tarama Başlıyor...\n")

    total_tp, total_fp, total_fn = 0, 0, 0

    with torch.no_grad():
        for i, (img_a, img_b, mask) in enumerate(test_loader):
            img_a, img_b, mask = img_a.to(device), img_b.to(device), mask.to(device)
            
            # 🚁 TAKTİK 2: ÇAPRAZ ATEŞ (TTA)
            pred_normal = model(img_a, img_b)
            pred_hflip = model(img_a.flip(3), img_b.flip(3)).flip(3)
            pred_vflip = model(img_a.flip(2), img_b.flip(2)).flip(2)
            
            # ResNet güçlü olduğu için eşiği 0.5'te tutuyoruz, kararı ortalamaya bırakıyoruz
            outputs = (pred_normal + pred_hflip + pred_vflip) / 3.0
            pred_mask = (torch.sigmoid(outputs) > 0.50).float()
            
            # 🛡️ TAKTİK 1: SUSTURUCU (Morphological Opening)
            eroded = -torch.nn.functional.max_pool2d(-pred_mask, kernel_size=5, stride=1, padding=2)
            final_pred = torch.nn.functional.max_pool2d(eroded, kernel_size=5, stride=1, padding=2)
            
            # İstihbarat Hesaplama
            tp = torch.sum(final_pred * mask).item()        
            fp = torch.sum(final_pred * (1 - mask)).item()  
            fn = torch.sum((1 - final_pred) * mask).item()  
            
            total_tp += tp
            total_fp += fp
            total_fn += fn

            if i % 50 == 0:
                print(f"📡 Radarla Tarama: {i}/{len(test_loader)} Bölge Temizlendi...")

    # ==========================================
    # 4. ŞANLI KARNE RAPORU
    # ==========================================
    precision = total_tp / (total_tp + total_fp + 1e-8)
    recall = total_tp / (total_tp + total_fn + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)

    print("\n" + "="*50)
    print("🏆 NÜKLEER SENTINEL-X NİHAİ OPERASYON RAPORU 🏆")
    print("="*50)
    print(f"🎯 Hassasiyet (Precision) : %{precision * 100:.2f}")
    print(f"🔍 Duyarlılık (Recall)    : %{recall * 100:.2f}")
    print(f"⭐ F-1 SKORU              : %{f1 * 100:.2f}")
    print("="*50)