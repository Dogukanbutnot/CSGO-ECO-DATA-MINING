"""
CS:GO Harita Kazananı Tahmin Projesi
Classification - Random Forest, Gradient Boosting & XGBoost
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# XGBoost import - eğer yüklü değilse Gradient Boosting kullanılacak
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
    print("✓ XGBoost başarıyla yüklendi!")
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠ XGBoost bulunamadı, Gradient Boosting kullanılacak")

# Görselleştirme ayarları
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("CS:GO HARITA KAZANANI TAHMİN PROJESİ")
print("Classification Analizi: Random Forest, Gradient Boosting & XGBoost")
print("="*80)

# ============================================================================
# 1. VERİ YÜKLEME VE HAZIRLAMA
# ============================================================================

print("\n[1] Veri yükleniyor...")
results_df = pd.read_csv('/mnt/user-data/uploads/results.csv', encoding='utf-8', on_bad_lines='skip')
picks_df = pd.read_csv('/mnt/user-data/uploads/picks.csv', encoding='utf-8', on_bad_lines='skip')
economy_df = pd.read_csv('/mnt/user-data/uploads/economy.csv', encoding='utf-8', on_bad_lines='skip')

print(f"Results veri boyutu: {results_df.shape}")
print(f"Picks veri boyutu: {picks_df.shape}")
print(f"Economy veri boyutu: {economy_df.shape}")

# Veri keşfi
print("\n[2] Veri yapısı inceleniyor...")
print("\nResults kolonları:")
print(results_df.columns.tolist())
print("\nİlk 3 satır:")
print(results_df.head(3))

print("\nPicks kolonları:")
print(picks_df.columns.tolist())
print("\nİlk 3 satır:")
print(picks_df.head(3))

print("\nEconomy kolonları (ilk 20):")
print(economy_df.columns.tolist()[:20])

# ============================================================================
# 2. FEATURE ENGINEERING - AŞAMA 1 (Rank ve Pick Özellikleri)
# ============================================================================

print("\n[3] Feature Engineering (Aşama 1)...")

# Results ve Picks birleştirme
merged_df = results_df.merge(
    picks_df[['match_id', 't1_picked_1', 't2_picked_1', 'inverted_teams']], 
    on='match_id', 
    how='left'
)

print(f"\nBirleştirilmiş veri boyutu: {merged_df.shape}")

# Özellik 1: Sıralama farkı (rank difference)
merged_df['rank_diff'] = merged_df['rank_1'] - merged_df['rank_2']

# Özellik 2: Hangi takım hangi haritayı seçti?
# t1_picked_1: Team 1'in seçtiği harita
# t2_picked_1: Team 2'nin seçtiği harita

def get_map_picker(row):
    """Haritayı hangi takımın seçtiğini belirle"""
    if pd.isna(row['t1_picked_1']) or pd.isna(row['t2_picked_1']):
        return 0  # Belirsiz
    elif row['_map'] == row['t1_picked_1']:
        return 1  # Team 1 seçti
    elif row['_map'] == row['t2_picked_1']:
        return 2  # Team 2 seçti
    else:
        return 0  # Kalan harita (left_over)

merged_df['map_picker'] = merged_df.apply(get_map_picker, axis=1)

# Özellik 3: CT tarafında başlama avantajı
# starting_ct: 1 ise team_1 CT başladı, 2 ise team_2 CT başladı
merged_df['t1_starts_ct'] = (merged_df['starting_ct'] == 1).astype(int)
merged_df['t2_starts_ct'] = (merged_df['starting_ct'] == 2).astype(int)

# Özellik 4: Harita one-hot encoding
map_dummies = pd.get_dummies(merged_df['_map'], prefix='map')
merged_df = pd.concat([merged_df, map_dummies], axis=1)

# Özellik 5: Home team seçimi (inverted_teams)
merged_df['is_inverted'] = merged_df['inverted_teams'].fillna(0)

# Hedef değişken: map_winner (1 veya 2)
merged_df['target'] = merged_df['map_winner']

print("\nÖlü özellikler:")
print(f"Rank farkı - ortalama: {merged_df['rank_diff'].mean():.2f}, std: {merged_df['rank_diff'].std():.2f}")
print(f"Harita seçici dağılımı:\n{merged_df['map_picker'].value_counts()}")
print(f"CT başlangıç dağılımı: T1={merged_df['t1_starts_ct'].sum()}, T2={merged_df['t2_starts_ct'].sum()}")

# ============================================================================
# 3. FEATURE ENGINEERING - AŞAMA 2 (Ekonomi Özellikleri)
# ============================================================================

print("\n[4] Feature Engineering (Aşama 2 - Ekonomi)...")

# Economy verilerinden ilk yarı (round 1-15) ekipman değerlerini hesapla
# İlk yarı team_1 ve team_2 için ortalama ekipman değerleri

economy_features = []

for idx, row in economy_df.iterrows():
    match_id = row['match_id']
    map_name = row['_map']
    
    # İlk 15 round için team_1 ekipman değerleri
    t1_equipment = []
    for i in range(1, 16):
        col_name = f'{i}_t1'
        if col_name in economy_df.columns and not pd.isna(row[col_name]):
            t1_equipment.append(row[col_name])
    
    # İlk 15 round için team_2 ekipman değerleri
    t2_equipment = []
    for i in range(1, 16):
        col_name = f'{i}_t2'
        if col_name in economy_df.columns and not pd.isna(row[col_name]):
            t2_equipment.append(row[col_name])
    
    # Ortalama, max, min değerler
    if t1_equipment and t2_equipment:
        economy_features.append({
            'match_id': match_id,
            '_map': map_name,
            't1_avg_equipment': np.mean(t1_equipment),
            't1_max_equipment': np.max(t1_equipment),
            't1_min_equipment': np.min(t1_equipment),
            't2_avg_equipment': np.mean(t2_equipment),
            't2_max_equipment': np.max(t2_equipment),
            't2_min_equipment': np.min(t2_equipment),
            'equipment_diff': np.mean(t1_equipment) - np.mean(t2_equipment),
            't1_equipment_std': np.std(t1_equipment),
            't2_equipment_std': np.std(t2_equipment)
        })

economy_features_df = pd.DataFrame(economy_features)
print(f"\nEkonomi özellikleri oluşturuldu: {economy_features_df.shape}")

# Ekonomi özelliklerini ana veriye ekle
final_df = merged_df.merge(
    economy_features_df,
    on=['match_id', '_map'],
    how='left'
)

print(f"Final veri boyutu: {final_df.shape}")
print(f"Ekonomi verisiyle eşleşen satır sayısı: {final_df['t1_avg_equipment'].notna().sum()}")

# Ekonomi özelliklerinin eksik değerlerini doldur (medyan ile)
economy_cols = ['t1_avg_equipment', 't1_max_equipment', 't1_min_equipment',
                't2_avg_equipment', 't2_max_equipment', 't2_min_equipment',
                'equipment_diff', 't1_equipment_std', 't2_equipment_std']

for col in economy_cols:
    if col in final_df.columns:
        final_df[col].fillna(final_df[col].median(), inplace=True)

# ============================================================================
# 4. MODEL İÇİN VERİ HAZIRLIĞI
# ============================================================================

print("\n[5] Model için veri hazırlanıyor...")

# Feature seçimi
feature_cols = (
    ['rank_diff', 'map_picker', 't1_starts_ct', 't2_starts_ct', 'is_inverted'] +
    [col for col in final_df.columns if col.startswith('map_') and col != 'map_winner'] +
    economy_cols
)

# Mevcut kolonları kontrol et
feature_cols = [col for col in feature_cols if col in final_df.columns and col not in ['map_winner', 'map_wins_1', 'map_wins_2']]

print(f"\nKullanılan özellik sayısı: {len(feature_cols)}")
print("Özellikler:")
for i, col in enumerate(feature_cols, 1):
    print(f"  {i}. {col}")

# Eksik değerleri kontrol et
X = final_df[feature_cols].copy()
y = final_df['target'].copy()

# Hedef değişkeni binary yap (1 -> 0, 2 -> 1)
y = y.map({1: 0, 2: 1})

# Eksik değerleri kontrol et ve temizle
print(f"\nEksik değerler:\n{X.isnull().sum()[X.isnull().sum() > 0]}")
print(f"\nHedef değişken dağılımı:\n{y.value_counts()}")

# Eksik satırları çıkar
valid_indices = ~X.isnull().any(axis=1) & ~y.isnull()
X = X[valid_indices]
y = y[valid_indices]

print(f"\nTemizlenmiş veri boyutu: {X.shape}")
print(f"Hedef değişken dağılımı (temizlenmiş):\n{y.value_counts()}")
print(f"Sınıf dengesizliği oranı: {y.value_counts()[1] / y.value_counts()[0]:.2f}")

# Train-Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain veri boyutu: {X_train.shape}")
print(f"Test veri boyutu: {X_test.shape}")

# ============================================================================
# 5. MODEL 1: RANDOM FOREST
# ============================================================================

print("\n" + "="*80)
print("MODEL 1: RANDOM FOREST CLASSIFIER")
print("="*80)

# Temel Random Forest modeli
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("\n[6] Random Forest eğitiliyor...")
rf_model.fit(X_train, y_train)

# Tahmin
y_pred_rf = rf_model.predict(X_test)
y_pred_proba_rf = rf_model.predict_proba(X_test)[:, 1]

# Performans metrikleri
print("\n[7] Random Forest Performans Metrikleri:")
print("-" * 50)
print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_rf):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_rf):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_rf):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba_rf):.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf, 
                          target_names=['Team 1 Kazandı', 'Team 2 Kazandı']))

# Cross-validation
cv_scores_rf = cross_val_score(rf_model, X_train, y_train, cv=5, 
                                scoring='accuracy', n_jobs=-1)
print(f"\n5-Fold Cross-Validation Accuracy: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std():.4f})")

# Feature importance
feature_importance_rf = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n[8] En Önemli Özellikler (Top 15):")
print("-" * 50)
print(feature_importance_rf.head(15).to_string(index=False))

# ============================================================================
# 6. MODEL 2: GRADIENT BOOSTING
# ============================================================================

print("\n" + "="*80)
print("MODEL 2: GRADIENT BOOSTING CLASSIFIER")
print("="*80)

# Gradient Boosting modeli
gb_model = GradientBoostingClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    random_state=42
)

print("\n[9] Gradient Boosting eğitiliyor...")
gb_model.fit(X_train, y_train)

# Tahmin
y_pred_gb = gb_model.predict(X_test)
y_pred_proba_gb = gb_model.predict_proba(X_test)[:, 1]

# Performans metrikleri
print("\n[10] Gradient Boosting Performans Metrikleri:")
print("-" * 50)
print(f"Accuracy: {accuracy_score(y_test, y_pred_gb):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_gb):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_gb):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_gb):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba_gb):.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_gb, 
                          target_names=['Team 1 Kazandı', 'Team 2 Kazandı']))

# Cross-validation
cv_scores_gb = cross_val_score(gb_model, X_train, y_train, cv=5, 
                                 scoring='accuracy', n_jobs=-1)
print(f"\n5-Fold Cross-Validation Accuracy: {cv_scores_gb.mean():.4f} (+/- {cv_scores_gb.std():.4f})")

# Feature importance
feature_importance_gb = pd.DataFrame({
    'feature': feature_cols,
    'importance': gb_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n[11] En Önemli Özellikler (Top 15):")
print("-" * 50)
print(feature_importance_gb.head(15).to_string(index=False))

# ============================================================================
# 7. MODEL 3: XGBOOST (eğer yüklüyse)
# ============================================================================

if XGBOOST_AVAILABLE:
    print("\n" + "="*80)
    print("MODEL 3: XGBOOST CLASSIFIER")
    print("="*80)

    # XGBoost modeli
    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss'
    )

    print("\n[12] XGBoost eğitiliyor...")
    xgb_model.fit(X_train, y_train)

    # Tahmin
    y_pred_xgb = xgb_model.predict(X_test)
    y_pred_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]

    # Performans metrikleri
    print("\n[13] XGBoost Performans Metrikleri:")
    print("-" * 50)
    print(f"Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred_xgb):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred_xgb):.4f}")
    print(f"F1-Score: {f1_score(y_test, y_pred_xgb):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba_xgb):.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_xgb, 
                              target_names=['Team 1 Kazandı', 'Team 2 Kazandı']))

    # Cross-validation
    cv_scores_xgb = cross_val_score(xgb_model, X_train, y_train, cv=5, 
                                     scoring='accuracy', n_jobs=-1)
    print(f"\n5-Fold Cross-Validation Accuracy: {cv_scores_xgb.mean():.4f} (+/- {cv_scores_xgb.std():.4f})")

    # Feature importance
    feature_importance_xgb = pd.DataFrame({
        'feature': feature_cols,
        'importance': xgb_model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\n[14] En Önemli Özellikler (Top 15):")
    print("-" * 50)
    print(feature_importance_xgb.head(15).to_string(index=False))
else:
    y_pred_xgb = None
    y_pred_proba_xgb = None
    cv_scores_xgb = None
    feature_importance_xgb = None

# ============================================================================
# 7. MODEL KARŞILAŞTIRMASI
# ============================================================================

print("\n" + "="*80)
print("MODEL KARŞILAŞTIRMASI")
print("="*80)

if XGBOOST_AVAILABLE:
    comparison_df = pd.DataFrame({
        'Metrik': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'CV Mean'],
        'Random Forest': [
            accuracy_score(y_test, y_pred_rf),
            precision_score(y_test, y_pred_rf),
            recall_score(y_test, y_pred_rf),
            f1_score(y_test, y_pred_rf),
            roc_auc_score(y_test, y_pred_proba_rf),
            cv_scores_rf.mean()
        ],
        'Gradient Boosting': [
            accuracy_score(y_test, y_pred_gb),
            precision_score(y_test, y_pred_gb),
            recall_score(y_test, y_pred_gb),
            f1_score(y_test, y_pred_gb),
            roc_auc_score(y_test, y_pred_proba_gb),
            cv_scores_gb.mean()
        ],
        'XGBoost': [
            accuracy_score(y_test, y_pred_xgb),
            precision_score(y_test, y_pred_xgb),
            recall_score(y_test, y_pred_xgb),
            f1_score(y_test, y_pred_xgb),
            roc_auc_score(y_test, y_pred_proba_xgb),
            cv_scores_xgb.mean()
        ]
    })
    
    # En iyi modeli belirle
    best_acc = comparison_df.loc[0, ['Random Forest', 'Gradient Boosting', 'XGBoost']].max()
    best_model_name = comparison_df.loc[0, ['Random Forest', 'Gradient Boosting', 'XGBoost']].idxmax()
else:
    comparison_df = pd.DataFrame({
        'Metrik': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'CV Mean'],
        'Random Forest': [
            accuracy_score(y_test, y_pred_rf),
            precision_score(y_test, y_pred_rf),
            recall_score(y_test, y_pred_rf),
            f1_score(y_test, y_pred_rf),
            roc_auc_score(y_test, y_pred_proba_rf),
            cv_scores_rf.mean()
        ],
        'Gradient Boosting': [
            accuracy_score(y_test, y_pred_gb),
            precision_score(y_test, y_pred_gb),
            recall_score(y_test, y_pred_gb),
            f1_score(y_test, y_pred_gb),
            roc_auc_score(y_test, y_pred_proba_gb),
            cv_scores_gb.mean()
        ]
    })
    
    # En iyi modeli belirle
    best_acc = comparison_df.loc[0, ['Random Forest', 'Gradient Boosting']].max()
    best_model_name = comparison_df.loc[0, ['Random Forest', 'Gradient Boosting']].idxmax()

print("\n" + comparison_df.to_string(index=False))
print(f"\n🏆 En iyi model: {best_model_name} (Accuracy: {best_acc:.4f})")

# ============================================================================
# 8. GÖRSELLEŞTİRME
# ============================================================================

print("\n[15] Görselleştirmeler oluşturuluyor...")

# Figür oluştur
if XGBOOST_AVAILABLE:
    fig = plt.figure(figsize=(24, 16))
    n_models = 3
else:
    fig = plt.figure(figsize=(20, 12))
    n_models = 2

# 1. Confusion Matrix - Random Forest
ax1 = plt.subplot(3, n_models, 1)
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Team 1', 'Team 2'],
            yticklabels=['Team 1', 'Team 2'])
plt.title('Random Forest - Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Gerçek')
plt.xlabel('Tahmin')

# 2. Confusion Matrix - Gradient Boosting
ax2 = plt.subplot(3, n_models, 2)
cm_gb = confusion_matrix(y_test, y_pred_gb)
sns.heatmap(cm_gb, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Team 1', 'Team 2'],
            yticklabels=['Team 1', 'Team 2'])
plt.title('Gradient Boosting - Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Gerçek')
plt.xlabel('Tahmin')

if XGBOOST_AVAILABLE:
    # 3. Confusion Matrix - XGBoost
    ax3 = plt.subplot(3, n_models, 3)
    cm_xgb = confusion_matrix(y_test, y_pred_xgb)
    sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Oranges',
                xticklabels=['Team 1', 'Team 2'],
                yticklabels=['Team 1', 'Team 2'])
    plt.title('XGBoost - Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('Gerçek')
    plt.xlabel('Tahmin')

# ROC Curve Karşılaştırması
if XGBOOST_AVAILABLE:
    ax_roc = plt.subplot(3, n_models, 4)
else:
    ax_roc = plt.subplot(2, 3, 3)
    
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)
fpr_gb, tpr_gb, _ = roc_curve(y_test, y_pred_proba_gb)
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC={roc_auc_score(y_test, y_pred_proba_rf):.3f})', linewidth=2)
plt.plot(fpr_gb, tpr_gb, label=f'Gradient Boosting (AUC={roc_auc_score(y_test, y_pred_proba_gb):.3f})', linewidth=2)

if XGBOOST_AVAILABLE:
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_pred_proba_xgb)
    plt.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC={roc_auc_score(y_test, y_pred_proba_xgb):.3f})', linewidth=2)

plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Karşılaştırması', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# Feature Importance - Random Forest
if XGBOOST_AVAILABLE:
    ax_fi_rf = plt.subplot(3, n_models, 5)
else:
    ax_fi_rf = plt.subplot(2, 3, 4)
    
top_features_rf = feature_importance_rf.head(10)
plt.barh(range(len(top_features_rf)), top_features_rf['importance'], color='steelblue')
plt.yticks(range(len(top_features_rf)), top_features_rf['feature'])
plt.xlabel('Önem Skoru')
plt.title('Random Forest - En Önemli 10 Özellik', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()

# Feature Importance - Gradient Boosting
if XGBOOST_AVAILABLE:
    ax_fi_gb = plt.subplot(3, n_models, 6)
else:
    ax_fi_gb = plt.subplot(2, 3, 5)
    
top_features_gb = feature_importance_gb.head(10)
plt.barh(range(len(top_features_gb)), top_features_gb['importance'], color='seagreen')
plt.yticks(range(len(top_features_gb)), top_features_gb['feature'])
plt.xlabel('Önem Skoru')
plt.title('Gradient Boosting - En Önemli 10 Özellik', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()

if XGBOOST_AVAILABLE:
    # Feature Importance - XGBoost
    ax_fi_xgb = plt.subplot(3, n_models, 7)
    top_features_xgb = feature_importance_xgb.head(10)
    plt.barh(range(len(top_features_xgb)), top_features_xgb['importance'], color='darkorange')
    plt.yticks(range(len(top_features_xgb)), top_features_xgb['feature'])
    plt.xlabel('Önem Skoru')
    plt.title('XGBoost - En Önemli 10 Özellik', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()

# Model Karşılaştırma Bar Chart
if XGBOOST_AVAILABLE:
    ax_comp = plt.subplot(3, n_models, 8)
    metrics_comparison = comparison_df.set_index('Metrik')[['Random Forest', 'Gradient Boosting', 'XGBoost']].head(5)
else:
    ax_comp = plt.subplot(2, 3, 6)
    metrics_comparison = comparison_df.set_index('Metrik')[['Random Forest', 'Gradient Boosting']].head(5)
    
metrics_comparison.plot(kind='bar', ax=ax_comp, width=0.8)
plt.title('Model Performans Karşılaştırması', fontsize=14, fontweight='bold')
plt.ylabel('Skor')
plt.xlabel('Metrik')
plt.xticks(rotation=45, ha='right')
plt.legend(loc='lower right')
plt.ylim([0, 1])
plt.grid(True, alpha=0.3, axis='y')

if XGBOOST_AVAILABLE:
    # Accuracy Detay Karşılaştırması
    ax_acc = plt.subplot(3, n_models, 9)
    models = ['RF', 'GB', 'XGB']
    accuracies = [
        accuracy_score(y_test, y_pred_rf),
        accuracy_score(y_test, y_pred_gb),
        accuracy_score(y_test, y_pred_xgb)
    ]
    colors = ['steelblue', 'seagreen', 'darkorange']
    bars = plt.bar(models, accuracies, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    plt.ylabel('Accuracy')
    plt.title('Model Accuracy Detay Karşılaştırması', fontsize=14, fontweight='bold')
    plt.ylim([0.7, 0.8])
    plt.grid(True, alpha=0.3, axis='y')
    
    # Bar üstüne değerleri yaz
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.002,
                f'{acc:.4f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('/home/claude/model_performance_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Görselleştirme kaydedildi: model_performance_analysis.png")

# ============================================================================
# 9. EKONOMİ ETKİSİ ANALİZİ
# ============================================================================

print("\n" + "="*80)
print("EKONOMİ ETKİSİ ANALİZİ")
print("="*80)

# Ekonomi özellikleriyle ve ekonomi özellikleri olmadan model performansını karşılaştır
# Ekonomi özellikleri olmadan modeli eğit
feature_cols_no_econ = [col for col in feature_cols if col not in economy_cols]
X_train_no_econ = X_train[feature_cols_no_econ]
X_test_no_econ = X_test[feature_cols_no_econ]

# Random Forest - Ekonomi olmadan
rf_model_no_econ = RandomForestClassifier(
    n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
)
rf_model_no_econ.fit(X_train_no_econ, y_train)
y_pred_rf_no_econ = rf_model_no_econ.predict(X_test_no_econ)
acc_rf_no_econ = accuracy_score(y_test, y_pred_rf_no_econ)

# Gradient Boosting - Ekonomi olmadan
gb_model_no_econ = GradientBoostingClassifier(
    n_estimators=200, max_depth=6, random_state=42
)
gb_model_no_econ.fit(X_train_no_econ, y_train)
y_pred_gb_no_econ = gb_model_no_econ.predict(X_test_no_econ)
acc_gb_no_econ = accuracy_score(y_test, y_pred_gb_no_econ)

print("\n[16] Ekonomi Özelliklerinin Etkisi:")
print("-" * 50)
print(f"Random Forest - Ekonomi ile: {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"Random Forest - Ekonomi olmadan: {acc_rf_no_econ:.4f}")
print(f"İyileşme: {(accuracy_score(y_test, y_pred_rf) - acc_rf_no_econ):.4f} ({((accuracy_score(y_test, y_pred_rf) / acc_rf_no_econ - 1) * 100):.2f}%)")
print()
print(f"Gradient Boosting - Ekonomi ile: {accuracy_score(y_test, y_pred_gb):.4f}")
print(f"Gradient Boosting - Ekonomi olmadan: {acc_gb_no_econ:.4f}")
print(f"İyileşme: {(accuracy_score(y_test, y_pred_gb) - acc_gb_no_econ):.4f} ({((accuracy_score(y_test, y_pred_gb) / acc_gb_no_econ - 1) * 100):.2f}%)")

if XGBOOST_AVAILABLE:
    # XGBoost - Ekonomi olmadan
    xgb_model_no_econ = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, random_state=42, n_jobs=-1
    )
    xgb_model_no_econ.fit(X_train_no_econ, y_train)
    y_pred_xgb_no_econ = xgb_model_no_econ.predict(X_test_no_econ)
    acc_xgb_no_econ = accuracy_score(y_test, y_pred_xgb_no_econ)
    
    print()
    print(f"XGBoost - Ekonomi ile: {accuracy_score(y_test, y_pred_xgb):.4f}")
    print(f"XGBoost - Ekonomi olmadan: {acc_xgb_no_econ:.4f}")
    print(f"İyileşme: {(accuracy_score(y_test, y_pred_xgb) - acc_xgb_no_econ):.4f} ({((accuracy_score(y_test, y_pred_xgb) / acc_xgb_no_econ - 1) * 100):.2f}%)")
else:
    acc_xgb_no_econ = None

# Ekonomi özellikleri görselleştirmesi
fig2 = plt.figure(figsize=(16, 10))

# 1. Ekonomi farkı vs Kazanan
ax1 = plt.subplot(2, 3, 1)
economy_diff_data = final_df[['equipment_diff', 'map_winner']].dropna()
plt.boxplot([economy_diff_data[economy_diff_data['map_winner']==1]['equipment_diff'],
             economy_diff_data[economy_diff_data['map_winner']==2]['equipment_diff']],
            labels=['Team 1 Kazandı', 'Team 2 Kazandı'])
plt.ylabel('Ekipman Farkı (T1 - T2)')
plt.title('Ekipman Farkı vs Harita Kazananı', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3, axis='y')

# 2. Ortalama ekipman değerleri
ax2 = plt.subplot(2, 3, 2)
winner_1 = final_df[final_df['map_winner']==1]
winner_2 = final_df[final_df['map_winner']==2]
x = np.arange(2)
width = 0.35
plt.bar(x - width/2, [winner_1['t1_avg_equipment'].mean(), winner_1['t2_avg_equipment'].mean()],
        width, label='Team 1 Kazandı', alpha=0.8)
plt.bar(x + width/2, [winner_2['t1_avg_equipment'].mean(), winner_2['t2_avg_equipment'].mean()],
        width, label='Team 2 Kazandı', alpha=0.8)
plt.ylabel('Ortalama Ekipman Değeri')
plt.title('Kazanana Göre Ortalama Ekipman Değerleri', fontsize=12, fontweight='bold')
plt.xticks(x, ['Team 1', 'Team 2'])
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

# 3. Ekonomi özelliklerinin önemi
ax3 = plt.subplot(2, 3, 3)
econ_importance = feature_importance_rf[feature_importance_rf['feature'].isin(economy_cols)]
if len(econ_importance) > 0:
    plt.barh(range(len(econ_importance)), econ_importance['importance'])
    plt.yticks(range(len(econ_importance)), econ_importance['feature'])
    plt.xlabel('Önem Skoru')
    plt.title('Ekonomi Özelliklerinin Önemi (RF)', fontsize=12, fontweight='bold')
    plt.gca().invert_yaxis()

# 4. Accuracy karşılaştırması
ax4 = plt.subplot(2, 3, 4)
if XGBOOST_AVAILABLE:
    models = ['Random Forest', 'Gradient Boosting', 'XGBoost']
    with_econ = [accuracy_score(y_test, y_pred_rf), accuracy_score(y_test, y_pred_gb), accuracy_score(y_test, y_pred_xgb)]
    without_econ = [acc_rf_no_econ, acc_gb_no_econ, acc_xgb_no_econ]
else:
    models = ['Random Forest', 'Gradient Boosting']
    with_econ = [accuracy_score(y_test, y_pred_rf), accuracy_score(y_test, y_pred_gb)]
    without_econ = [acc_rf_no_econ, acc_gb_no_econ]
    
x = np.arange(len(models))
width = 0.35
plt.bar(x - width/2, with_econ, width, label='Ekonomi ile', alpha=0.8)
plt.bar(x + width/2, without_econ, width, label='Ekonomi olmadan', alpha=0.8)
plt.ylabel('Accuracy')
plt.title('Ekonomi Özelliklerinin Model Performansına Etkisi', fontsize=12, fontweight='bold')
plt.xticks(x, models, rotation=15, ha='right')
plt.legend()
plt.ylim([0.5, 0.8])
plt.grid(True, alpha=0.3, axis='y')

# 5. Ekipman değeri dağılımı
ax5 = plt.subplot(2, 3, 5)
plt.hist(final_df['t1_avg_equipment'], bins=50, alpha=0.5, label='Team 1', density=True)
plt.hist(final_df['t2_avg_equipment'], bins=50, alpha=0.5, label='Team 2', density=True)
plt.xlabel('Ortalama Ekipman Değeri')
plt.ylabel('Yoğunluk')
plt.title('Ekipman Değeri Dağılımı', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# 6. Rank vs Ekonomi scatter
ax6 = plt.subplot(2, 3, 6)
scatter_data = final_df[['rank_diff', 'equipment_diff', 'map_winner']].dropna()
scatter_data_1 = scatter_data[scatter_data['map_winner']==1]
scatter_data_2 = scatter_data[scatter_data['map_winner']==2]
plt.scatter(scatter_data_1['rank_diff'], scatter_data_1['equipment_diff'], 
           alpha=0.3, label='Team 1 Kazandı', s=20)
plt.scatter(scatter_data_2['rank_diff'], scatter_data_2['equipment_diff'], 
           alpha=0.3, label='Team 2 Kazandı', s=20)
plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
plt.axvline(x=0, color='k', linestyle='--', alpha=0.3)
plt.xlabel('Sıralama Farkı (Rank Diff)')
plt.ylabel('Ekipman Farkı (Equipment Diff)')
plt.title('Sıralama vs Ekonomi Farkı', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/economy_impact_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Ekonomi analizi görseli kaydedildi: economy_impact_analysis.png")

# ============================================================================
# 10. ÖZET RAPOR
# ============================================================================

print("\n" + "="*80)
print("PROJE ÖZET RAPORU")
print("="*80)

if XGBOOST_AVAILABLE:
    models_summary = f"""
🤖 MODELLER:
1. Random Forest Classifier
   - n_estimators: 200
   - max_depth: 15
   - Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}
   - ROC-AUC: {roc_auc_score(y_test, y_pred_proba_rf):.4f}
   
2. Gradient Boosting Classifier
   - n_estimators: 200
   - max_depth: 6
   - Accuracy: {accuracy_score(y_test, y_pred_gb):.4f}
   - ROC-AUC: {roc_auc_score(y_test, y_pred_proba_gb):.4f}

3. XGBoost Classifier
   - n_estimators: 200
   - max_depth: 6
   - Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}
   - ROC-AUC: {roc_auc_score(y_test, y_pred_proba_xgb):.4f}

🏆 EN İYİ MODEL: {best_model_name}

💰 EKONOMİ ETKİSİ:
- Random Forest iyileşmesi: {((accuracy_score(y_test, y_pred_rf) / acc_rf_no_econ - 1) * 100):.2f}%
- Gradient Boosting iyileşmesi: {((accuracy_score(y_test, y_pred_gb) / acc_gb_no_econ - 1) * 100):.2f}%
- XGBoost iyileşmesi: {((accuracy_score(y_test, y_pred_xgb) / acc_xgb_no_econ - 1) * 100):.2f}%

📈 ÖNEMLİ BULGULAR:
- Ekonomi özellikleri model performansını artırdı
- En önemli özellik (RF): {feature_importance_rf.iloc[0]['feature']}
- En önemli özellik (GB): {feature_importance_gb.iloc[0]['feature']}
- En önemli özellik (XGB): {feature_importance_xgb.iloc[0]['feature']}
- Modeller ~{accuracy_score(y_test, y_pred_rf):.1%} doğrulukla harita kazananını tahmin edebiliyor
"""
else:
    models_summary = f"""
🤖 MODELLER:
1. Random Forest Classifier
   - n_estimators: 200
   - max_depth: 15
   - Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}
   - ROC-AUC: {roc_auc_score(y_test, y_pred_proba_rf):.4f}
   
2. Gradient Boosting Classifier
   - n_estimators: 200
   - max_depth: 6
   - Accuracy: {accuracy_score(y_test, y_pred_gb):.4f}
   - ROC-AUC: {roc_auc_score(y_test, y_pred_proba_gb):.4f}

🏆 EN İYİ MODEL: {best_model_name}

💰 EKONOMİ ETKİSİ:
- Random Forest iyileşmesi: {((accuracy_score(y_test, y_pred_rf) / acc_rf_no_econ - 1) * 100):.2f}%
- Gradient Boosting iyileşmesi: {((accuracy_score(y_test, y_pred_gb) / acc_gb_no_econ - 1) * 100):.2f}%

📈 ÖNEMLİ BULGULAR:
- Ekonomi özellikleri model performansını artırdı
- En önemli özellik (RF): {feature_importance_rf.iloc[0]['feature']}
- En önemli özellik (GB): {feature_importance_gb.iloc[0]['feature']}
- Modeller ~{accuracy_score(y_test, y_pred_rf):.1%} doğrulukla harita kazananını tahmin edebiliyor
"""

print(f"""
📊 VERİ SETİ BİLGİLERİ:
- Toplam maç sayısı: {len(merged_df)}
- Eğitim veri boyutu: {X_train.shape[0]} örnek
- Test veri boyutu: {X_test.shape[0]} örnek
- Özellik sayısı: {len(feature_cols)}
- Ekonomi verisiyle eşleşen maç sayısı: {final_df['t1_avg_equipment'].notna().sum()}

🎯 ÖZELLİKLER:
✓ Takım sıralamaları (rank_1, rank_2)
✓ Sıralama farkı (rank_diff)
✓ Harita seçimi bilgisi (map_picker)
✓ CT/T başlangıç tarafı (starting_ct)
✓ Harita tipi (one-hot encoded)
✓ Ekonomi özellikleri (ilk yarı ekipman değerleri)
  - Ortalama, maksimum, minimum ekipman değerleri
  - Ekipman farkı ve standart sapma
{models_summary}
✅ PROJE TAMAMLANDI!
""")

print("="*80)
print("Tüm sonuçlar başarıyla kaydedildi!")
print("Grafikler:")
print("  - model_performance_analysis.png")
print("  - economy_impact_analysis.png")
print("="*80)
