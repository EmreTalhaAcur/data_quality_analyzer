from collections import Counter
from src.config import IMBALANCE_RATIO_THRESH

def analyze_dataset_balance(labels):
    """Etiket dağılımını inceler, denge oranını hesaplar ve mimari risk analizi yapar."""
    counts = Counter(labels)
    
    if not counts:
        return {"status": "Empty Dataset"}
        
    max_class_id = max(counts, key=counts.get)
    min_class_id = min(counts, key=counts.get)
    
    max_count = counts[max_class_id]
    min_count = counts[min_class_id]
    
    # Denge Oranı Hesaplama (Sıfıra bölünme korumalı)
    imbalance_ratio = max_count / (min_count if min_count > 0 else 1)
    is_imbalanced = imbalance_ratio > IMBALANCE_RATIO_THRESH
    
    return {
        "distribution": dict(counts),
        "imbalance_ratio": imbalance_ratio,
        "is_imbalanced": is_imbalanced,
        "dominant_class": max_class_id,
        "minority_class": min_class_id
    }