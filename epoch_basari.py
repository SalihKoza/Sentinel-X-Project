import torch
import os

# Yolları ayarla
weights_path = './weights_final'
best_path = os.path.join(weights_path, 'sentinel_x_BEST.pth')

def compare_models(path1, path2):
    model1 = torch.load(path1, map_location='cpu')
    model2 = torch.load(path2, map_location='cpu')
    
    # Tüm katmanların ağırlıklarını tek tek kontrol et
    for key in model1.keys():
        if not torch.equal(model1[key], model2[key]):
            return False
    return True

if not os.path.exists(best_path):
    print("❌ BEST dosyası bulunamadı!")
else:
    print(f"🎯 Sentinel-X: Gerçek Ağırlık Karşılaştırması Başlıyor...\n")
    found = False
    
    for i in range(1, 11):
        epoch_path = os.path.join(weights_path, f'sentinel_x_epoch{i}.pth')
        
        if os.path.exists(epoch_path):
            if compare_models(best_path, epoch_path):
                print(f"🌟 ŞAMPİYON TESPİT EDİLDİ: Epoch {i}")
                print(f"🏆 Bu turdaki ağırlıklar BEST modeliyle %100 örtüşüyor.")
                found = True
                break
            else:
                print(f"➖ Epoch {i} farklı ağırlıklara sahip.")
    
    if not found:
        print("\n⚠️ İlginç! Eğer hiçbir eşleşme yoksa, BEST dosyası Epoch 10'dan sonra kaydedilen son hal olabilir.")