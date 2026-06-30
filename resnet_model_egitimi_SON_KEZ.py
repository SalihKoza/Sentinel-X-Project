import os
import time
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from PIL import Image

print("--- 🧠 VE 🔥: NÜKLEER BEYİN (RESNET-34) İNŞA EDİLİYOR (TALİM MODÜLÜ AKTİF!) ---")

# ==========================================
# 1. VERİ YÜKLEYİCİSİ VE TALİM ALANI
# ==========================================
DATA_DIR = "./SentinelX_Patch" # Gerçek veri klasörümüz

class SentinelResNetDataset(Dataset):
    def __init__(self, split_name):
        self.split_name = split_name
        self.dir_A = os.path.join(DATA_DIR, split_name, 'A')
        self.dir_B = os.path.join(DATA_DIR, split_name, 'B')
        self.dir_label = os.path.join(DATA_DIR, split_name, 'label')
        
        self.images = [f for f in os.listdir(self.dir_A) if f.endswith(('.png', '.jpg'))]

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        image_A = Image.open(os.path.join(self.dir_A, img_name)).convert("RGB")
        image_B = Image.open(os.path.join(self.dir_B, img_name)).convert("RGB")
        mask = Image.open(os.path.join(self.dir_label, img_name)).convert("L")
        
        # 1. Fotoğrafları PyTorch Tensor Formatına Çevir
        image_A = TF.to_tensor(image_A)
        image_B = TF.to_tensor(image_B)
        mask = TF.to_tensor(mask)
        
        # 2. 🚁 ASKERİ TALİM (DATA AUGMENTATION) - SADECE EĞİTİMDE!
        if self.split_name == 'train':
            # %50 İhtimalle Yatay Çevir
            if random.random() > 0.5:
                image_A = TF.hflip(image_A)
                image_B = TF.hflip(image_B)
                mask = TF.hflip(mask)
            # %50 İhtimalle Dikey Çevir
            if random.random() > 0.5:
                image_A = TF.vflip(image_A)
                image_B = TF.vflip(image_B)
                mask = TF.vflip(mask)
                
        # 3. ResNet İçin Zorunlu ImageNet Normalizasyonu
        image_A = TF.normalize(image_A, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        image_B = TF.normalize(image_B, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        # 4. Maske Eşikleme (Siyah-Beyaz Netleştirme)
        mask = (mask > 0.5).float()
        
        return image_A, image_B, mask

# DataLoader kurulumu (Batch 8, RTX 4060 için ideal)
train_dataset = SentinelResNetDataset('train')
test_dataset = SentinelResNetDataset('test')
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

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
# 3. ZIRHLI KAYIP FONKSİYONU (BCEDiceLoss)
# ==========================================
class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, inputs, targets):
        bce_loss = self.bce(inputs, targets)
        inputs_sigmoid = torch.sigmoid(inputs)
        intersection = (inputs_sigmoid * targets).sum()
        dice_loss = 1 - (2. * intersection + 1) / (inputs_sigmoid.sum() + targets.sum() + 1)
        return bce_loss + dice_loss

# ==========================================
# 4. MOTORU ÇALIŞTIR VE ATEŞLE
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiameseResNet34UNet().to(device)
    criterion = BCEDiceLoss()
    
    # Colab'deki efsanevi ayar (AdamW ve weight_decay)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    EPOCHS = 10
    best_val_loss = float('inf')
    os.makedirs('weights_resnet', exist_ok=True)

    print(f"🖥️ İşlemci: {device.type.upper()} | Model Parametreleri: {sum(p.numel() for p in model.parameters()):,}")
    print("🚀 NÜKLEER BAŞLIK ATEŞLENDİ! RTX 4060 TAM KAPASİTE...\n")

    for epoch in range(EPOCHS):
        start_time = time.time()
        
        # EĞİTİM AŞAMASI
        model.train()
        train_loss = 0.0
        for i, (A, B, mask) in enumerate(train_loader):
            A, B, mask = A.to(device), B.to(device), mask.to(device)
            optimizer.zero_grad()
            outputs = model(A, B)
            loss = criterion(outputs, mask)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
            if i % 100 == 0:
                print(f"📡 Train Batch {i}/{len(train_loader)} | Anlık Kayıp: {loss.item():.4f}")

        avg_train_loss = train_loss / len(train_loader)

        # DOĞRULAMA (VAL) AŞAMASI
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for A, B, mask in val_loader:
                A, B, mask = A.to(device), B.to(device), mask.to(device)
                outputs = model(A, B)
                loss = criterion(outputs, mask)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)

        # MODEL KAYDETME (Sadece en iyiyi kaydeder)
        save_msg = ""
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            model_save_path = f"./weights_resnet_final/resnet34_epoch_{epoch+1}_valloss_{avg_val_loss:.4f}.pth"
            torch.save(model.state_dict(), model_save_path)
            save_msg = "🌟 YENİ REKOR KAYDEDİLDİ!"

        print(f"\n✅ Epoch {epoch+1} Özet:")
        print(f"   > Süre: {time.time()-start_time:.1f}sn")
        print(f"   > Train Loss: {avg_train_loss:.4f}")
        print(f"   > Val Loss:   {avg_val_loss:.4f} {save_msg}\n")
        print("-" * 50)