import os
import cv2
import numpy as np
from tqdm import tqdm

def crop_dataset(input_root, output_root, patch_size=256, stride=256):
    """
    1024x1024 görüntüleri daha küçük parçalara bölerek veri setini büyütür.
    """
    splits = ['train', 'test']
    folders = ['A', 'B', 'label']
    
    for split in splits:
        print(f"🔄 {split} bölümü işleniyor...")
        for folder in folders:
            in_dir = os.path.join(input_root, 'LEVIR-CD+', split, folder)
            out_dir = os.path.join(output_root, 'SentinelX_Patch', split, folder)
            os.makedirs(out_dir, exist_ok=True)
            
            filenames = [f for f in os.listdir(in_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
            
            for fname in tqdm(filenames, desc=f"{folder} klasörü"):
                img = cv2.imread(os.path.join(in_dir, fname))
                h, w = img.shape[:2]
                
                # Kırpma döngüsü
                count = 0
                for y in range(0, h - patch_size + 1, stride):
                    for x in range(0, w - patch_size + 1, stride):
                        patch = img[y:y+patch_size, x:x+patch_size]
                        # Yeni isim formatı: orijinalisim_patch_0.png
                        new_name = f"{os.path.splitext(fname)[0]}_p{count}.png"
                        cv2.imwrite(os.path.join(out_dir, new_name), patch)
                        count += 1

# Ayarlar
current_dir = os.getcwd()
output_dir = os.getcwd() # Aynı dizinde SentinelX_Patch klasörü oluşturur

crop_dataset(current_dir, output_dir, patch_size=256, stride=256)
print("\n✅ Kırpma operasyonu tamamlandı! Veri seti SentinelX_Patch klasörüne mühürlendi.")