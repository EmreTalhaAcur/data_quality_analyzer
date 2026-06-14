import cv2
import numpy as np
from src.quality_engine import detect_blur, detect_low_light, detect_duplicates
from src.balance_engine import analyze_dataset_balance

def create_mock_images():
    """Hatalı ve kirli görsel senaryolarını piksellerle simüle eder."""
    # 1. Standart Net Resim
    img_normal = np.zeros((300, 300, 3), dtype=np.uint8) + 120
    cv2.putText(img_normal, "NET", (100, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
    
    # 2. Bulanık (Blur) Resim
    img_blur = cv2.GaussianBlur(img_normal, (25, 25), 0)
    
    # 3. Düşük Işıklı (Karanlık) Resim
    img_low_light = np.zeros((300, 300, 3), dtype=np.uint8) + 15  # Piksel değerleri sıfıra yakın
    
    # 4. Mükerrer (Duplicate) Resim -> İlkinin birebir kopyası
    img_duplicate = img_normal.copy()
    
    return [img_normal, img_blur, img_low_light, img_duplicate]

def main():
    print("=== DATA QUALITY & BALANCE ANALYZER STARTING ===\n")
    
    # 1. VERİ SÜZME: Görsel Kalite Analizi
    images = create_mock_images()
    image_names = ["Resim_0 (Normal)", "Resim_1 (Blurry)", "Resim_2 (Dark)", "Resim_3 (Duplicate)"]
    
    print("📋 [1/2] GÖRSEL KALİTE KONTROL TARAMASI:")
    for idx, img in enumerate(images):
        is_blurry, blur_val = detect_blur(img)
        is_dark, light_val = detect_low_light(img)
        
        status = []
        if is_blurry: status.append(f"❌ BLUR (Var: {blur_val:.1f})")
        if is_dark: status.append(f"❌ LOW-LIGHT (Ort parlaklık: {light_val:.1f})")
        
        status_str = " | ".join(status) if status else "✅ Temiz (Pass)"
        print(f" -> {image_names[idx]}: {status_str}")
        
    # Kopya Kontrolü
    dup_pairs = detect_duplicates(images)
    for pair in dup_pairs:
        print(f" -> ⚠️ DUPLICATE DETECTED: {image_names[pair[0]]} ile {image_names[pair[1]]} birebir aynı!")

    # 2. DENGE SÜZME: Sınıf Dağılım ve Varyans Analizi (Burası Dengeyi Ölçer)
    # Simülasyon: 18 adet Sağlam Çuval (Sınıf 0), 2 adet Kusurlu Çuval (Sınıf 1)
    mock_labels = [0]*18 + [1]*2
    balance_report = analyze_dataset_balance(mock_labels)
    
    print("\n📊 [2/2] VERİ SETİ DENGE VE EQUILIBRIUM ANALİZİ:")
    print(f" -> Sınıf Dağılımları : {balance_report['distribution']}")
    print(f" -> İvme / Denge Oranı: {balance_report['imbalance_ratio']:.1f}x")
    
    if balance_report['is_imbalanced']:
        print("\n🚨 SENSÖR/MÜHENDİSLİK ALARMI: AGRESİF SINIF DENGESİZLİĞİ (CLASS IMBALANCE) DETECTED!")
        print(f"   Dominant Sınıf : ID {balance_report['dominant_class']} (Sağlam Ürün grubu ezici çoğunlukta)")
        print(f"   Azınlık Sınıf  : ID {balance_report['minority_class']} (Kusurlu Ürün grubu veride boğulmuş)")
        print("-" * 65)
        print("💡 Senior Çözüm Mimari Önerileri:")
        print("   1. Azınlık sınıfa (ID 1) Mosaic veya Color Jitter 'Augmentation' uygulayın.")
        print("   2. Eğitim adımında Loss fonksiyonuna sınıf ağırlıklandırması (Class Weights) ekleyin.")
        print("   3. Rastgele Train/Val ayrımı yaparken 'Stratified Split' kullanarak dengeyi koruyun.")
    else:
        print("\n✅ VERİ SETİ DENGELİ: Model eğitimi için sınıfsal dağılım kararlı seviyede.")

if __name__ == "__main__":
    main()