# 🎮 CS:GO Map Winner Prediction - Classification Project

Bu proje, Counter-Strike: Global Offensive (CS:GO) profesyonel maçlarından toplanan verilerle, harita kazananını tahmin eden bir machine learning classification sistemidir.

## 🎯 Proje Hedefi

Maç başlamadan veya harita seçimleri tamamlandıktan sonra, hangi takımın haritayı kazanacağını tahmin etmek.

## 📊 Veri Setleri

- **results.csv**: 45,773 harita sonucu
- **picks.csv**: 16,035 harita seçim bilgisi
- **economy.csv**: 43,234 round ekonomi verisi

## 🏆 Sonuçlar

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Random Forest | **76.33%** | **83.91%** |
| Gradient Boosting | 75.02% | 83.27% |

**Önemli Bulgu:** Ekonomi özellikleri model performansını **%31 artırdı!**

## 💡 En Önemli Özellikler

1. **Ekipman Farkı** (equipment_diff) - %20.4
2. **Sıralama Farkı** (rank_diff) - %11.9
3. **Harita Seçimi** (map_picker) - %10.8
4. **Ekipman Standart Sapması** - %6.6 & %5.8
5. **Ortalama Ekipman Değerleri** - %4.8 & %4.3

## 🚀 Kurulum ve Çalıştırma

### Gereksinimler
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Çalıştırma
```bash
python csgo_map_winner_prediction.py
```

## 📁 Proje Dosyaları

```
📦 CS:GO Map Winner Prediction
├── 📄 csgo_map_winner_prediction.py   # Ana Python scripti
├── 📄 PROJE_RAPORU.md                 # Detaylı proje raporu
├── 📊 model_performance_analysis.png  # Model performans grafikleri
├── 📊 economy_impact_analysis.png     # Ekonomi analizi grafikleri
└── 📄 README.md                       # Bu dosya
```

## 🔧 Feature Engineering

### Temel Özellikler
- Takım sıralamaları ve sıralama farkı
- Harita seçim bilgisi (hangi takım seçti?)
- CT/T başlangıç tarafı
- Harita tipleri (one-hot encoded)

### Ekonomi Özellikleri (İlk Yarı)
- Ortalama, maksimum, minimum ekipman değerleri
- Ekipman farkı (T1 - T2)
- Ekipman standart sapması

## 📈 Model Performansı

### Random Forest (En İyi Model)
- **Accuracy**: 76.33%
- **Precision**: 74.67%
- **Recall**: 74.08%
- **F1-Score**: 74.37%
- **ROC-AUC**: 83.91%

### Cross-Validation
- 5-Fold CV Mean: 76.58% (±0.44%)

## 💰 Ekonomi Etkisi

| Model | Ekonomi ile | Ekonomi olmadan | İyileşme |
|-------|-------------|-----------------|----------|
| Random Forest | 76.33% | 58.18% | **+31.19%** |
| Gradient Boosting | 75.02% | 60.23% | **+24.55%** |

## 🎓 Öğrenilen Dersler

1. **Ekonomi kritik**: İlk yarı ekipman değerleri kazananı belirlemede en önemli faktör
2. **Sıralama önemli ama yeterli değil**: Tek başına %58 accuracy, ekonomi ile %76
3. **Harita seçimi stratejik**: Kendi seçtiği haritada oynayan takım avantajlı
4. **Tutarlılık kazandırır**: Ekonomik volatilite düşük takımlar daha başarılı

## 🔮 Gelecek Geliştirmeler

- [ ] Tüm 30 round ekonomi verisi
- [ ] Player-level features (K/D, ADR, rating)
- [ ] Pistol round kazananı
- [ ] Round momentum analizi
- [ ] Time series/Sequential modeller (LSTM)
- [ ] Round-by-round probabilistic tahmin
- [ ] Hyperparameter optimization

## 💼 Kullanım Alanları

- E-spor bahis platformları
- Takım analizi ve koçluk
- Canlı maç yayını analitiği
- Fantasy e-spor

## 📚 Teknoloji Stack

- **Python 3.x**
- **pandas** - Veri manipülasyonu
- **numpy** - Numerik işlemler
- **scikit-learn** - Machine learning
- **matplotlib/seaborn** - Görselleştirme

## 👨‍💻 Geliştirici

Veri madenciliği classification projesi

## 📜 Lisans

Bu proje eğitim amaçlıdır.

## 🙏 Teşekkürler

CS:GO profesyonel maç verilerini sağlayan topluluk ve organizasyonlara teşekkürler.

---

⭐ **Star vermeyi unutmayın!**

🐛 **Bug bulursanız issue açın!**

💬 **Sorularınız için iletişime geçin!**
