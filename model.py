import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from tqdm import tqdm

# ==========================================
# 1. VERİ YÜKLEYİCİ (SentinelX_Patch Dizini)
# ==========================================
class SentinelPatchDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.split_dir = os.path.join(root_dir, 'SentinelX_Patch', split)
        self.a_path = os.path.join(self.split_dir, 'A')
        self.b_path = os.path.join(self.split_dir, 'B')
        self.label_path = os.path.join(self.split_dir, 'label')
        # Dosya sayımı: Train: 10192, Test: 5568
        self.filenames = sorted(os.listdir(self.a_path))
        self.transform = transform

    def __len__(self): return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img_a = Image.open(os.path.join(self.a_path, fname)).convert('RGB')
        img_b = Image.open(os.path.join(self.b_path, fname)).convert('RGB')
        mask = Image.open(os.path.join(self.label_path, fname)).convert('L')

        if self.transform:
            img_a = self.transform(img_a)
            img_b = self.transform(img_b)
            mask = transforms.ToTensor()(mask)
        return img_a, img_b, mask

# ==========================================
# 2. SENTINEL-X MİMARİSİ (Siamese UNet-Like)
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
# 3. ANA EĞİTİM VE DOĞRULAMA DÖNGÜSÜ
# ==========================================
def validate(model, loader, criterion, device):
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for img_a, img_b, mask in loader:
            img_a, img_b, mask = img_a.to(device), img_b.to(device), mask.to(device)
            output = model(img_a, img_b)
            val_loss += criterion(output, mask).item()
    return val_loss / len(loader)

if __name__ == '__main__':
    # CHECKLIST 1: CUDA Teyidi
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ Donanım Kontrolü: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
    # CHECKLIST 2: Performans Optimizasyonu
    torch.backends.cudnn.benchmark = True 

    # Ayarlar
    root_dir = os.getcwd()
    batch_size = 8 # RTX 4060 için optimize
    epochs = 10
    lr = 0.0005
    best_val_loss = float('inf')

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Loaderlar (Windows num_workers=4 ile hızlandırıldı)
    train_loader = DataLoader(SentinelPatchDataset(root_dir, 'train', transform), 
                              batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(SentinelPatchDataset(root_dir, 'test', transform), 
                            batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = SentinelX().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    os.makedirs('./weights_final', exist_ok=True)

    print(f"🚀 Operasyon Başlıyor: {len(train_loader.dataset)} eğitim, {len(val_loader.dataset)} test verisi.")

    for epoch in range(epochs):
        # Eğitim Fazı
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Tur {epoch+1}/{epochs} [Eğitim]")
        for img_a, img_b, mask in pbar:
            print("✅ İlk veri paketi GPU'ya ulaştı!")
            img_a, img_b, mask = img_a.to(device), img_b.to(device), mask.to(device)
            optimizer.zero_grad()
            output = model(img_a, img_b)
            loss = criterion(output, mask)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        # CHECKLIST 3: Validation Fazı
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = validate(model, val_loader, criterion, device)
        
        print(f"📊 Tur {epoch+1} Özeti -> Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # CHECKLIST 4: En İyi Modeli Mühürleme
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), './weights_final/sentinel_x_BEST.pth')
            print(f"🌟 Yeni rekor! En iyi model güncellendi.")
        
        torch.save(model.state_dict(), f'./weights_final/sentinel_x_epoch{epoch+1}.pth')

    print("✅ Harekat Başarıyla Tamamlandı!")