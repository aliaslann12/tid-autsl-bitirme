# Türk İşaret Dili (TİD) Tanıma — AUTSL, Keypoint Transformer

Skeleton-based isolated **Turkish Sign Language** recognition on the **AUTSL** dataset (226 signs).
Videolardan MediaPipe ile vücut ve el noktaları çıkarılır, hafif bir Transformer (1,31 M parametre) ile sınıflandırılır.
*(English summary at the bottom.)*

## Sonuçlar (imzacıdan bağımsız değerlendirme)

| Küme | Örnek | Top-1 | Top-5 |
|---|---|---|---|
| Validation | 4418 | %90.15 | %97.17 |
| **Test** | **3742** | **%88.80** | **%97.84** |

Test ve validation kümelerindeki kişiler eğitimde hiç görülmemiştir (AUTSL resmi bölünmesi: 31 / 6 / 6 kişi).

![Öğrenme eğrileri](results/full_curves.png)

## Yöntem

1. **Keypoint çıkarma:** MediaPipe Tasks (Pose Landmarker + Hand Landmarker), her 2. kare; kare başına 75 nokta (33 vücut + 2×21 el).
2. **Ön işleme:** üst vücut (pose 0–24) + iki el = 67 nokta (x, y); ellerin görünmediği baş/son kareleri kırpma; eksik kareleri en yakın kareyle doldurma; omuz merkezine göre kaydırma ve omuz genişliğine göre ölçekleme; 32 kareye yeniden örnekleme.
3. **Öznitelikler (kare başına 354):** global koordinatlar, bileğe göre normalize el şekli, hız (kareler arası fark), el görünürlük bayrakları.
4. **Model:** 4 katmanlı Transformer encoder (d_model 192, 4 head, FF 384), [CLS] token, öğrenilen konum gömmesi.
5. **Eğitim:** AdamW (lr 1e-3, weight decay 0.05), 5 epoch warmup + cosine, label smoothing 0.1, dropout 0.3, gradient clipping, mixed precision; augmentation: zaman kırpma/hız, ±15° döndürme, ölçek, kaydırma, eğme, gürültü, yatay çevirme. Early stopping (patience 20) ve en iyi validation modelinin saklanması.

## Repo içeriği

| Dosya | Açıklama |
|---|---|
| `TID_AUTSL_Bitirme.ipynb` | Tüm kod: veri indirme, keypoint çıkarma (Bölüm A), eğitim ve test (Bölüm B) |
| `model/tid_transformer.pt` | Eğitilmiş model (state_dict + ayarlar + sınıf isimleri), ~5 MB |
| `model/model_config.json` | Hiperparametreler ve sonuçlar |
| `results/full_curves.png` | Loss / doğruluk / öğrenme oranı eğrileri |
| `results/full_history.csv` | Epoch epoch train/validation değerleri |
| `results/full_test_report.csv` | Her işaret için precision / recall / F1 |
| `results/full_confused_pairs.csv` | En çok karıştırılan işaret çiftleri |
| `results/full_results.json` | Validation ve test top-1 / top-5 |

## Kullanım

**Baştan eğitmek için:** notebook'u Google Colab'de aç. Bölüm A'yı CPU çalışma zamanında (veri indirme + keypoint çıkarma), Bölüm B'yi GPU çalışma zamanında (eğitim + test) çalıştır. İlk denemede `QUICK_TEST = True` ile küçük bir alt kümede dene.

**Hazır modeli kullanmak için:** notebook'taki B3 (ön işleme: `preprocess`, `resample`, `make_features`) ve B5 (`SignTransformer`) hücrelerini tanımla, sonra:

```python
import torch, numpy as np
ck  = torch.load("model/tid_transformer.pt", map_location="cpu", weights_only=False)
cfg = ck["cfg"]; CLASS_NAMES = ck["class_names"]
model = SignTransformer(ck["feat_dim"], len(CLASS_NAMES), cfg["target_len"], cfg["d_model"],
                        cfg["n_layers"], cfg["n_heads"], cfg["ff_dim"], cfg["dropout"])
model.load_state_dict(ck["model"]); model.eval()

# seq: MediaPipe'tan (T, 75, 3) dizi — notebook'taki extract_keypoints(video_yolu) ile elde edilir
s, p = preprocess(seq)
x = make_features(resample(s.astype(np.float32), cfg["target_len"]), resample(p.astype(np.float32), cfg["target_len"]))
prob = model(torch.from_numpy(x)[None]).softmax(1)[0]
print([(CLASS_NAMES[i], float(prob[i])) for i in prob.argsort(descending=True)[:3]])
```

Gereksinimler: Python 3.10+, PyTorch 2.x, NumPy, pandas, OpenCV, `mediapipe==0.10.35` (sadece keypoint çıkarma için).

## Veri seti

AUTSL bu repoya **dahil değildir** (yalnızca akademik kullanım lisansı). ChaLearn LAP sayfasından kayıt olup indirebilirsiniz: <https://lap.chalearn.eu/dataset/54>. Arşiv şifreleri veri sayfasında yer alır.

## Kaynak

O. M. Sincan and H. Y. Keles, "AUTSL: A Large Scale Multi-Modal Turkish Sign Language Dataset and Baseline Methods," *IEEE Access*, 2020. [arXiv:2008.00932](https://arxiv.org/abs/2008.00932)

---

### English summary

Isolated sign recognition for Turkish Sign Language on AUTSL (226 signs, signer-independent split). MediaPipe pose + hand keypoints (67 points, 32 frames, 354 features per frame) are classified by a 4-layer Transformer encoder (1.31M parameters). **Test: 88.80% top-1, 97.84% top-5.** The repository contains the full Colab notebook (data preparation, training, evaluation), the trained model and result files. The dataset itself is not included; obtain it from ChaLearn LAP.
