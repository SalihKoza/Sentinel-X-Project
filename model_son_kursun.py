import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
import os
import torch.optim as optim
import random

# ==========================================
# 1. SİYAM MODEL MİMARİSİ (SENTINEL-X İSKELETİ)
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
# 2. GİZLİ SİLAH: DİNAMİK BCE + DICE LOSS
# ==========================================
class DynamicBceDiceLoss(nn.Module):
    def __init__(self, dice_weight=0.559, smooth=1.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        
        # Dinamik odaklanma (Boş alan hesaplaması)
        beta = torch.mean(1.0 - targets) 
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        # Binalara ağırlık verme
        weighted_bce = bce * beta * targets + bce * (1.0 - beta) * (1.0 - targets)
        weighted_bce = torch.mean(weighted_bce)
        
        # Dice Kaybı
        intersection = torch.sum(probs * targets, dim=(1,2,3))
        union = torch.sum(probs, dim=(1,2,3)) + torch.sum(targets, dim=(1,2,3))
        dice_score = (2. * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - torch.mean(dice_score)
        
        return weighted_bce + self.dice_weight * dice_loss

# ==========================================
# 3. VERİ YÜKLEYİCİ (ZIRH DELİCİ: ORTAK AUGMENTASYON VE DİNAMİK BÖLME)
# ==========================================
class SentinelDataset(Dataset):
    def __init__(self, root_dir, mode='train', val_split=0.1):
        self.root_dir = root_dir
        # Bütün resimleri alfabetik sırayla al
        all_images = sorted(os.listdir(os.path.join(root_dir, 'A')))
        
        # Nereden böleceğimizi hesapla (Örn: %10'unu Val için ayır)
        split_idx = int(len(all_images) * (1 - val_split))
        
        # Eğitimi ve Doğrulamayı ayır
        if mode == 'train':
            self.images = all_images[:split_idx]
            self.augment = True  # Eğitirken resimleri çevir
        elif mode == 'val':
            self.images = all_images[split_idx:]
            self.augment = False # Doğrulama yaparken resimleri sabit tut

        self.normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_a = Image.open(os.path.join(self.root_dir, 'A', img_name)).convert('RGB')
        img_b = Image.open(os.path.join(self.root_dir, 'B', img_name)).convert('RGB')
        mask = Image.open(os.path.join(self.root_dir, 'label', img_name)).convert('L')

        # EĞİTİM FAZINDA: %50 ihtimalle resimleri ve maskeyi aynı yöne çevir
        if self.augment:
            if random.random() > 0.5:
                img_a = TF.hflip(img_a)
                img_b = TF.hflip(img_b)
                mask = TF.hflip(mask)

            if random.random() > 0.5:
                img_a = TF.vflip(img_a)
                img_b = TF.vflip(img_b)
                mask = TF.vflip(mask)
                
        # Tensore çevir ve normalize et
        img_a = TF.to_tensor(img_a)
        img_b = TF.to_tensor(img_b)
        mask = TF.to_tensor(mask)

        img_a = self.normalize(img_a)
        img_b = self.normalize(img_b)
        mask = (mask > 0.5).float() # Kesin binarizasyon

        return img_a, img_b, mask

# ==========================================
# 4. NİHAİ ATEŞLEME: TRAIN + VAL DÖNGÜSÜ
# ==========================================
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ Donanım Tespit Edildi: {device}")
    print("🚀 Sentinel-X: SON KURŞUN EĞİTİM MOTORU BAŞLATILIYOR...")

    # SADECE TRAIN KLASÖRÜNÜ VERİYORUZ
    train_dir = './SentinelX_Patch/train' 
    
    if not os.path.exists(train_dir):
        print(f"❌ HATA: {train_dir} klasörü bulunamadı!")
        exit()

    # SİHİR BURADA: Aynı klasörü veriyoruz ama 'mode' ile %90'a %10 bölüyoruz!
    train_dataset = SentinelDataset(train_dir, mode='train', val_split=0.1)
    val_dataset = SentinelDataset(train_dir, mode='val', val_split=0.1) 
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    
    print(f"📦 Dinamik Bölünme: Eğitim ({len(train_dataset)}) | Doğrulama ({len(val_dataset)}) görüntü.")

    # ... (KODUN GERİ KALAN KISMI - model, criterion, EPOCHS döngüsü - AYNI KALACAK) ...
    
    print(f"📦 Eğitim: {len(train_dataset)} | Doğrulama (Val): {len(val_dataset)} görüntü yüklendi.")

    model = SentinelX().to(device)
    criterion = DynamicBceDiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

    EPOCHS = 10
    os.makedirs('weights_new', exist_ok=True)

    for epoch in range(EPOCHS):
        # --- 1. EĞİTİM FAZI ---
        model.train()
        train_running_loss = 0.0
        print(f"\n" + "="*45)
        print(f"🔥 EPOCH {epoch+1}/{EPOCHS} BAŞLADI")
        print("="*45)
        
        for i, (img_a, img_b, mask) in enumerate(train_loader):
            img_a, img_b, mask = img_a.to(device), img_b.to(device), mask.to(device)

            optimizer.zero_grad()
            outputs = model(img_a, img_b)
            loss = criterion(outputs, mask)
            loss.backward()
            optimizer.step()
            
            train_running_loss += loss.item()
            
            if i % 50 == 0:
                print(f"📡 Train Batch {i}/{len(train_loader)} | Anlık Kayıp: {loss.item():.4f}")

        epoch_train_loss = train_running_loss / len(train_loader)

        # --- 2. DOĞRULAMA (VAL) FAZI ---
        model.eval()
        val_running_loss = 0.0
        
        with torch.no_grad(): 
            for img_a, img_b, mask in val_loader:
                img_a, img_b, mask = img_a.to(device), img_b.to(device), mask.to(device)
                
                outputs = model(img_a, img_b)
                loss = criterion(outputs, mask)
                val_running_loss += loss.item()
                
        epoch_val_loss = val_running_loss / len(val_loader)

        # --- 3. RAPORLAMA VE KAYDETME ---
        print("-" * 45)
        print(f"✅ Epoch {epoch+1} Özet:")
        print(f"   > Train Loss: {epoch_train_loss:.4f} (Modelin Öğrenme Hatası)")
        print(f"   > Val Loss:   {epoch_val_loss:.4f} (Modelin Gerçek Dünya Hatası)")
        print("-" * 45)
        
        save_path = f'./weights_new/sentinel_x_epoch_{epoch+1}_valloss_{epoch_val_loss:.4f}.pth'
        torch.save(model.state_dict(), save_path)
        print(f"💾 Ağırlıklar kaydedildi: {save_path}")
        
    print("\n🎉 Operasyon Tamamlandı! En düşük Val Loss'a sahip dosyayı 'weights_new' klasöründen seç.")