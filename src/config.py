# Kalite Eşikleri
BLUR_LAPLACIAN_THRESH = 100.0  # Bu değerin altı bulanık (blur) kabul edilir
LIGHT_MEAN_THRESH = 50.0       # Piksel ortalaması bu değerin altı karanlıktır

# Sınıf Dengesi Eşikleri
# En çok örneğe sahip sınıf, en az örneğe sahip sınıftan kaç kat fazla olabilir?
# Eğer bu oran (Max/Min) 3.0 katı geçerse sistem "Class Imbalance" alarmı verir.
IMBALANCE_RATIO_THRESH = 3.0