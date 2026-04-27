# 🚀 CS:GO Map Winner Prediction - Kurulum ve Çalıştırma Rehberi

## 📋 Gereksinimler

- Python 3.8 veya üzeri
- pip (Python paket yöneticisi)

## 🔧 Kurulum Adımları

### 1. Kütüphaneleri Yükleyin

**Seçenek A: requirements.txt ile (Önerilen)**
```bash
pip install -r requirements.txt
```

**Seçenek B: Manuel kurulum**
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

**Seçenek C: XGBoost ile (En iyi performans için)**
```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost
```

### 2. Veri Dosyalarını Hazırlayın

Aşağıdaki CSV dosyalarının script ile aynı dizinde veya belirtilen yolda olduğundan emin olun:
- `results.csv` - Maç sonuçları
- `picks.csv` - Harita seçimleri
- `economy.csv` - Ekonomi verileri

**Not:** Script içinde dosya yolları `/mnt/user-data/uploads/` olarak ayarlıdır. Kendi sisteminizde çalıştırıyorsanız, script'teki bu yolları güncelleyin:

```python
# Script'in başında (satır ~28-30):
results_df = pd.read_csv('results.csv', encoding='utf-8', on_bad_lines='skip')
picks_df = pd.read_csv('picks.csv', encoding='utf-8', on_bad_lines='skip')
economy_df = pd.read_csv('economy.csv', encoding='utf-8', on_bad_lines='skip')
```

## ▶️ Çalıştırma

```bash
python csgo_map_winner_prediction.py
```

## 📊 Çıktılar

Script çalıştırıldığında şunları üretir:

1. **Terminal Çıktısı:**
   - Veri yükleme ve ön işleme bilgileri
   - Model eğitim süreçleri
   - Performans metrikleri (Accuracy, Precision, Recall, F1, ROC-AUC)
   - Feature importance listesi
   - Model karşılaştırması

2. **Görselleştirme Dosyaları:**
   - `model_performance_analysis.png` - Model performans grafikleri (6-9 panel)
   - `economy_impact_analysis.png` - Ekonomi etkisi analizi (6 panel)

3. **Çalışma Süresi:**
   - Yaklaşık 2-3 dakika (veri setine bağlı)

## 🎯 Beklenen Sonuçlar

### Random Forest ile:
- **Accuracy:** ~76.3%
- **ROC-AUC:** ~83.9%
- **Cross-Validation:** ~76.6%

### XGBoost ile (eğer yüklüyse):
- **Accuracy:** ~77.0-77.5%
- **ROC-AUC:** ~84.0-85.0%
- **Cross-Validation:** ~76.8-77.2%

## ❗ Sorun Giderme

### ModuleNotFoundError: No module named 'X'

**Çözüm:** İlgili kütüphaneyi yükleyin
```bash
pip install X  # X yerine eksik kütüphane adını yazın
```

**Yaygın eksik kütüphaneler:**
```bash
pip install matplotlib
pip install seaborn
pip install pandas
pip install scikit-learn
pip install xgboost
```

### FileNotFoundError: [Errno 2] No such file or directory: 'results.csv'

**Çözüm 1:** CSV dosyalarını script ile aynı dizine koyun

**Çözüm 2:** Script içindeki dosya yollarını güncelleyin (satır ~28-30)

### Memory Error veya MemoryError

**Çözüm:** Daha küçük bir veri seti kullanın veya RAM'i artırın
```python
# Script'te satır ~90 civarında train_test_split oranını değiştirin:
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y  # 0.2'den 0.3'e çıkar
)
```

### XGBoost bulunamadı uyarısı

Bu **normal** bir durumdur! Script otomatik olarak Gradient Boosting kullanacaktır.

**XGBoost eklemek için:**
```bash
pip install xgboost
```

Sonra scripti tekrar çalıştırın - otomatik algılanacaktır.

## 🎨 Grafikleri Görüntüleme

Oluşturulan PNG dosyaları herhangi bir resim görüntüleyici ile açılabilir:

**Windows:**
```bash
start model_performance_analysis.png
```

**Mac:**
```bash
open model_performance_analysis.png
```

**Linux:**
```bash
xdg-open model_performance_analysis.png
# veya
eog model_performance_analysis.png
```

## 🔍 Kodda Değişiklik Yapma

### Model Parametrelerini Ayarlama

**Random Forest (satır ~162):**
```python
rf_model = RandomForestClassifier(
    n_estimators=200,      # Ağaç sayısı (artır: daha yavaş ama potansiyel daha iyi)
    max_depth=15,          # Maksimum derinlik (artır: overfitting riski)
    min_samples_split=5,   # Split için minimum örnek
    min_samples_leaf=2,    # Leaf için minimum örnek
    random_state=42
)
```

**Gradient Boosting (satır ~199):**
```python
gb_model = GradientBoostingClassifier(
    n_estimators=200,      # Ağaç sayısı
    max_depth=6,           # Maksimum derinlik
    learning_rate=0.1,     # Öğrenme hızı (düşür: daha yavaş ama stabil)
    subsample=0.8,         # Alt örnekleme oranı
    random_state=42
)
```

**XGBoost (satır ~222, eğer yüklüyse):**
```python
xgb_model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)
```

### Train-Test Split Oranını Değiştirme

```python
# Satır ~90 civarı
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 0.2 = %20 test, %80 train
    random_state=42, 
    stratify=y
)
```

## 📚 Ek Kaynaklar

- **Proje Raporu:** `PROJE_RAPORU.md` - Detaylı analiz ve bulgular
- **XGBoost Karşılaştırması:** `XGBOOST_KARSILASTIRMA.md` - XGBoost hakkında her şey
- **README:** `README.md` - Proje özeti

## 💡 İpuçları

1. **İlk Çalıştırma:** Veri yükleme ve feature engineering ~30 saniye sürer
2. **Model Eğitimi:** Her model ~20-30 saniye sürer
3. **Grafikler:** Otomatik olarak kaydedilir, açılmaz (manuel açmanız gerekir)
4. **Çıktı Dosyaları:** Mevcut dizine kaydedilir
5. **Tekrar Çalıştırma:** Grafikler üzerine yazılır (backup almayı unutmayın)

## 🎓 Script Hakkında

- **Satır Sayısı:** ~500
- **Fonksiyon Sayısı:** 0 (linear script)
- **Model Sayısı:** 2-3 (XGBoost durumuna göre)
- **Görsel Sayısı:** 12-15 panel
- **Veri Boyutu:** ~31,000 örnek (ekonomi verisi olanlar)

## 📞 Destek

Sorun yaşarsanız:
1. Terminal çıktısını kontrol edin
2. requirements.txt'deki tüm kütüphaneleri yüklediğinizden emin olun
3. Python versiyonunuzun 3.8+ olduğunu doğrulayın
4. CSV dosyalarının doğru yolda olduğunu kontrol edin

---

**Kolay gelsin! 🎮🎯**
