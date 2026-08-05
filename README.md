# 💎 Diamond Price Prediction with Machine Learning & SVR Optimization

Bu proje, elmasların fiziksel ve niteliksel özelliklerini (`carat`, `cut`, `color`, `clarity`, `depth`, `table`, `x`, `y`, `z`) kullanarak piyasa fiyatlarını tahmin etmek amacıyla geliştirilmiş bir Makine Öğrenmesi çalışmasıdır. 

Çalışma kapsamında Lineer Regresyon ve Destek Vektör Regresyonu (SVR) modelleri uygulanmış, SVR modeli `GridSearchCV` ile hiperparametre optimizasyonuna tabi tutularak yüksek tahmin başarısı elde edilmiştir.

---

## 📌 Proje Özet Paneli / Project Executive Summary

| Model | MAE ($) | MSE | R² Score | Adjusted R² |
| :--- | :--- | :--- | :--- | :--- |
| **Linear Regression** | 807.73 | 1,510,582.10 | %90.60 | %90.59 |
| **Default SVR** | 1321.52 | 7,818,823.25 | %51.34 | %51.31 |
| **Optimized SVR (GridSearchCV)** | **312.86** | **373,469.59** | **%97.68** | **%97.67** |

---

## 🚀 Öne Çıkan Bulgular / Key Findings

* **Lineer Regresyon:** %90.60 R² başarısı ile güçlü bir başlangıç modeli (baseline) oluşturmuş ancak verideki karmaşık ve doğrusal olmayan ilişkileri tam olarak çözememiştir.
* **Varsayılan SVR (Default):** Varsayılan $C=1.0$ parametresinin yetersiz kalması nedeniyle $7.000 üzerindeki elmas fiyatlarını tahmin edemeyip ciddi bir eksik öğrenme (underfitting) yaşamış ve %51.34 R² skoru vermiştir.
* **Optimize SVR (GridSearchCV):** Ön araştırmalar doğrultusunda belirlenen $C=1000$, $\gamma=0.1$ ve `kernel='rbf'` parametreleriyle eğitilen model, underfitting sorununu tamamen çözmüştür. R² skorunu **%97.68**'e çıkarırken ortalama hatayı (MAE) **$312.86** seviyesine düşürerek en başarılı model olmuştur.

---

## 🛠️ Kullanılan Teknolojiler / Tech Stack

* **Language:** Python 3.x
* **Libraries:** `Pandas`, `NumPy`, `Scikit-learn`, `Matplotlib`, `Seaborn`
* **Models:** Linear Regression, Support Vector Regression (SVR), GridSearchCV

---

## 💻 Örnek Inference / External Data Testing

Optimize edilen SVR modeli (`grid`) üzerinde dışarıdan tanımlanan örnek bir elmas verisi test edilmiştir:

```python
import pandas as pd

# 1. Dışarıdan gelen ham veri
yeni_veri = pd.DataFrame([{
    'carat': 0.7, 'cut': 3, 'color': 2, 'clarity': 4,
    'depth': 61.5, 'table': 55.0, 'x': 5.7, 'y': 5.75, 'z': 3.5
}])

# 2. Ölçeklendirme (Data Leakage engellenerek var olan scaler kullanılır)
yeni_veri_scaled = scaler.transform(yeni_veri)

# 3. Optimize SVR ile tahmin alma
tahmin = grid.predict(yeni_veri_scaled)
print(f"Tahmin Edilen Fiyat: ${tahmin[0]:.2f}")
# Output: Tahmin Edilen Fiyat: $2527.40