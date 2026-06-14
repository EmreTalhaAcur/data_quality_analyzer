import cv2
import numpy as np
from src.config import BLUR_LAPLACIAN_THRESH, LIGHT_MEAN_THRESH

def detect_blur(image):
    """Laplacian matrisinin varyansına bakarak resmin bulanık olup olmadığını çözer."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    is_blurry = variance < BLUR_LAPLACIAN_THRESH
    return is_blurry, variance

def detect_low_light(image):
    """Resmin ortalama parlaklık değerini hesaplayarak karanlık kontrolü yapar."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_brightness = np.mean(gray)
    is_dark = mean_brightness < LIGHT_MEAN_THRESH
    return is_dark, mean_brightness

def detect_duplicates(image_list):
    """Listedeki resimleri pikselsel olarak (MSE) kıyaslayarak mükerrerleri bulur."""
    duplicates_found = []
    num_images = len(image_list)
    
    for i in range(num_images):
        for j in range(i + 1, num_images):
            img1, img2 = image_list[i], image_list[j]
            
            if img1.shape == img2.shape:
                # İki matris arasındaki Ortalama Karesel Hata (MSE)
                mse = np.mean((img1.astype("float") - img2.astype("float")) ** 2)
                # MSE sıfıra ne kadar yakınsa resimler o kadar birebir kopyadır
                if mse < 1.0:
                    duplicates_found.append((i, j))
                    
    return duplicates_found
