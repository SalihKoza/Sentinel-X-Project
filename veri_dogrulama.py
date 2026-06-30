import os

def check_patched_dataset(patch_path):
    if not os.path.exists(patch_path):
        print(f"❌ HATA: '{patch_path}' klasörü henüz oluşmamış veya yolu yanlış!")
        return

    splits = ['train', 'test']
    sub_folders = ['A', 'B', 'label']

    print(f"📁 Patched Veri Seti Kontrol Ediliyor: {patch_path}\n")
    print(f"{'Bölüm':<10} | {'Klasör':<8} | {'Yeni Dosya Sayısı'}")
    print("-" * 45)

    for split in splits:
        for folder in sub_folders:
            folder_path = os.path.join(patch_path, split, folder)
            if os.path.exists(folder_path):
                count = len([f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))])
                print(f"{split:<10} | {folder:<8} | {count}")
            else:
                print(f"⚠️ EKSİK: {split}/{folder}")

    print("-" * 45)
    print("💡 Beklenen: Her 'train' klasöründe ~10.192, her 'test' klasöründe ~5.568 dosya.")

# SentinelX_Patch klasörünün yolunu ver
current_dir = os.getcwd()
patch_folder_name = 'SentinelX_Patch'
check_patched_dataset(os.path.join(current_dir, patch_folder_name))