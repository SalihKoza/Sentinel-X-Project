import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import os
import random
import numpy as np

# ==========================================
# [MODEL MİMARİSİ: SiameseResNet34UNet - Değişmedi]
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
        e0 = self.encoder0(x); e1 = self.encoder1(self.maxpool(e0)) 
        e2 = self.encoder2(e1); e3 = self.encoder3(e2); e4 = self.encoder4(e3)
        return e0, e1, e2, e3, e4

    def forward(self, t1, t2):
        t1_e0, t1_e1, t1_e2, t1_e3, t1_e4 = self.forward_once(t1)
        t2_e0, t2_e1, t2_e2, t2_e3, t2_e4 = self.forward_once(t2)
        d0, d1, d2, d3, d4 = [torch.abs(a-b) for a, b in zip([t1_e0, t1_e1, t1_e2, t1_e3, t1_e4], [t2_e0, t2_e1, t2_e2, t2_e3, t2_e4])]
        u4 = self.conv4(torch.cat([self.upconv4(d4), d3], dim=1))
        u3 = self.conv3(torch.cat([self.upconv3(u4), d2], dim=1))
        u2 = self.conv2(torch.cat([self.upconv2(u3), d1], dim=1))
        u1 = self.conv1(torch.cat([self.upconv1(u2), d0], dim=1)) 
        return self.final_conv(u1)

# ==========================================
# 2. OPERASYON VE RENKLENDİRME
# ==========================================
def save_article_results():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights_path = './weights_resnet_final/resnet34_epoch_10_valloss_0.5462.pth'
    test_dir = './SentinelX_Patch/test'
    output_folder = './Makale_Gorselleri'
    os.makedirs(output_folder, exist_ok=True)
    
    model = SiameseResNet34UNet().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    
    # Değişim olan 5 görseli seç (Eşik: 1200 piksel)
    label_path = os.path.join(test_dir, 'label')
    target_files = [f for f in os.listdir(label_path) if f.endswith(('.png', '.jpg'))]
    random.shuffle(target_files)
    
    selected = []
    for f in target_files:
        mask_data = np.array(Image.open(os.path.join(label_path, f)).convert('L'))
        if np.sum(mask_data > 128) > 1200:
            selected.append(f)
        if len(selected) == 5: break
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    for i, fname in enumerate(selected):
        print(f"🎨 Renklendiriliyor: {fname}")
        
        img_a = Image.open(os.path.join(test_dir, 'A', fname)).convert('RGB')
        img_b = Image.open(os.path.join(test_dir, 'B', fname)).convert('RGB')
        label = Image.open(os.path.join(test_dir, 'label', fname)).convert('L')
        
        input_a = transform(img_a).unsqueeze(0).to(device)
        input_b = transform(img_b).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(input_a, input_b)
            prediction = torch.sigmoid(output).squeeze().cpu().numpy()
            pred_mask = (prediction > 0.5).astype(np.uint8)

        # 🌈 RENK DÜZELTMESİ: Tahmini Cyan (Turkuaz) Rengine Çevir
        # Arka plan siyah (0,0,0), Binalar Cyan (0, 255, 255)
        colored_pred = np.zeros((256, 256, 3), dtype=np.uint8)
        colored_pred[pred_mask == 1] = [0, 255, 255] # Cyan rengi
        pred_img_final = Image.fromarray(colored_pred)

        # Dosya Kayıtları
        base = f"Texas_Loc{i+1}"
        img_a.save(os.path.join(output_folder, f"{base}_A_T1.png"))
        img_b.save(os.path.join(output_folder, f"{base}_B_T2.png"))
        label.save(os.path.join(output_folder, f"{base}_C_GroundTruth.png"))
        pred_img_final.save(os.path.join(output_folder, f"{base}_D_SentinelX_Prediction.png"))

        # Ekranda Göster
        if i == 0:
            plt.figure(figsize=(15, 4))
            plt.subplot(141); plt.imshow(img_a); plt.title("Eski (T1)"); plt.axis('off')
            plt.subplot(142); plt.imshow(img_b); plt.title("Yeni (T2)"); plt.axis('off')
            plt.subplot(143); plt.imshow(label, cmap='gray'); plt.title("Gerçek Değişim"); plt.axis('off')
            # Tahmini renkli gösteriyoruz
            plt.subplot(144); plt.imshow(colored_pred); plt.title("Sentinel-X Tahmini (Cyan)"); plt.axis('off')
            plt.tight_layout()

    print(f"\n✅ Operasyon tamam. Tahminler '{output_folder}' içinde Cyan rengiyle mühürlendi.")
    plt.show()

if __name__ == '__main__':
    save_article_results()