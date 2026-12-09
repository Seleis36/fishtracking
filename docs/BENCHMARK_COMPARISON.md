# Benchmark & Comparatif — Fluidité du suivi + Ancien vs Nouveau modèle

*Mesuré en live le 2026-12-07 sur Intel CPU (`LA-KBOFA-25857`, PyTorch 2.15, Ultralytics 8.4.165), avec `eval/benchmark_compare.py`, `eval/coco_eval.py`, `eval/track_stats.py` et `eval/bench_latency.py`.*

---

## 1. Amélioration de la fluidité du tracking (Avant vs Après)

### Causes du problème observé
Lorsqu'un poisson se déplace et que le détecteur hésite pendant 2 à 10 frames (flou de mouvement, virage de profil, occlusion partielle), l'ancien pipeline coupait net l'affichage :
1. **Étouffement de la récupération basse confiance** : `configs/shark_tank.yaml` filtrait le détecteur à `conf: 0.25`, alors que `ocsort_fish_buffered.yaml` attend `track_low_thresh: 0.10` pour son second passage ByteTrack/OC-SORT. Les détections entre `0.10` et `0.25` n'arrivaient jamais au tracker.
2. **Aucune prédiction sur les courtes coupures** : `Tracker.update()` ne renvoyait que les pistes appariées à la frame courante ; un poisson perdu 3 frames disparaissait puis réapparaissait plus loin.
3. **Absence de lissage des boîtes avec `iou_buffer`** : le mode buffered IoU sautait la boîte lissée Kalman d'Ultralytics et renvoyait la boîte brute, provoquant du tremblement (jitter) des centroïdes et labels.

### Modifications apportées
- **Alignement automatique `conf` ↔ `track_low_thresh`** (`run.py`, `configs/shark_tank.yaml`) : le détecteur descend automatiquement à `0.10` sans créer de faux positifs (car `new_track_thresh: 0.45` reste inchangé : seules les pistes déjà actives peuvent consommer la bande `0.10–0.35`).
- **`TrackSmoother`** (`fishfinder/tracker.py`) :
  - **Filtre alpha-beta sans retard** (`smooth_alpha: 0.60`, `vel_alpha: 0.40`) sur les boîtes non-bufferisées et translation synchronisée des polygones.
  - **Coasting amorti sur courtes coupures** (`coast_s: 0.50`, `coast_min_hits: 3`, `coast_damping: 0.88`) : prolonge la trajectoire des poissons confirmés pendant une courte perte, ralentit doucement s'ils s'arrêtent, et coupe net s'ils sortent des bords du cadre.
  - **Isolation du vote d'espèce** (`fishfinder/pipeline.py`, `fishfinder/species.py`) : les frames prédites (`predicted=True`) maintiennent l'affichage de l'espèce acquise sans injecter de faux votes dans `TrackSpeciesVoter`.
- **Interpolation offline** (`tools/render_tracks.py`) : interpolation linéaire des trous résiduels (`--max-gap-s 0.5`) et lissage zéro-phase (`--smooth 0.7`) lors du rendu à partir d'un log Parquet/CSV.

### Résultats mesurés en live (OC-SORT buffered, `stride=2`)

| Clip | Modèle | Mode | Coupures (`track_gaps`) ↓ | Frames manquantes (`gap%`) ↓ | Jitter centroïde ↓ | ID churn ↓ | Tracks < 1 s ↓ | Durée médiane ↑ | Poissons / frame | Flips espèce ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`shark_part0`** (fixe, 76 s) | Ancien OBB | Avant (`raw`) | 192 | 18.32% | 1.28 px | 17.53 | 29.4% | 2.04 s | 5.67 | 4.0% |
| **`shark_part0`** (fixe, 76 s) | Ancien OBB | **Après (`smooth`)** | **47 (−75.5%)** | **4.17% (−77.2%)** | **0.67 px (−47.7%)** | **12.06 (−31.2%)** | **10.2% (−65.3%)** | **2.83 s (+38.7%)** | **7.72** *(15.1% coast)* | 4.2% |
| **`shark_part0`** (fixe, 76 s) | Nouveau YOLO11n-seg | Avant (`raw`) | 314 | 16.18% | 1.49 px | 15.10 | 30.2% | 2.42 s | 9.88 | 3.7% |
| **`shark_part0`** (fixe, 76 s) | Nouveau YOLO11n-seg | **Après (`smooth`)** | **59 (−81.2%)** | **3.27% (−79.8%)** | **1.20 px (−19.5%)** | **10.72 (−29.0%)** | **13.8% (−54.3%)** | **3.17 s (+31.0%)** | **13.33** *(12.8% coast)* | **3.3%** |
| **`shark_test2`** (mobile, 56 s) | Ancien OBB | Avant (`raw`) | 720 | 21.56% | 4.00 px | 16.94 | 30.3% | 2.15 s | 16.05 | 6.7% |
| **`shark_test2`** (mobile, 56 s) | Ancien OBB | **Après (`smooth`)** | **130 (−81.9%)** | **5.75% (−73.3%)** | **1.75 px (−56.3%)** | **12.30 (−27.4%)** | **15.7% (−48.2%)** | **3.65 s (+69.8%)** | **21.59** *(15.7% coast)* | 6.9% |
| **`shark_test2`** (mobile, 56 s) | Nouveau YOLO11n-seg | Avant (`raw`) | 634 | 15.85% | 2.97 px | 18.06 | 33.8% | 1.88 s | 20.87 | 4.5% |
| **`shark_test2`** (mobile, 56 s) | Nouveau YOLO11n-seg | **Après (`smooth`)** | **127 (−80.0%)** | **4.25% (−73.2%)** | **2.14 px (−27.9%)** | **13.23 (−26.7%)** | **23.1% (−31.7%)** | **2.68 s (+42.6%)** | **26.62** *(13.6% coast)* | **4.0%** |

- Les vidéos comparatives côte à côte sont générées dans `runs/benchmark/part0_smooth_before_vs_after.mp4` et `runs/benchmark/part0_old_vs_new_model.mp4`.

---

## 2. Benchmark en live : Ancien modèle vs Nouveau modèle local (`fish.tar`)

### Inventaire des poids locaux vérifiés
| Fichier | Architecture / Tâche | Paramètres | Bassin / Classes | Comparable sur bassin requins ? |
|---|---|---:|---|---|
| `models/projex_yolo11_obb_v13.pt` *(ancien)* | YOLO11n-OBB @640 | 2.66 M | **Bassin requins** (14 classes, entraîné sur v13 leaky) | **Oui (baseline historique)** |
| `weights/seg/y11nseg_cpu60.pt` *(nouveau local)* | YOLO11n-seg @640 | 2.85 M | **Bassin requins** (13 classes, split leak-free `shark_tank_v1`, 60 epochs CPU) | **Oui** |
| `models/best_26n_detect.pt` | YOLO26n-det @640 | 2.51 M | Autre bassin récifal (8 classes : Apogon, Chirurgien, Labre, ...) | Non (autre bassin — 0.8 det/frame sur requins) |
| `models/best_26n_seg.pt` | YOLO26n-seg @640 | 3.06 M | Autre bassin récifal (8 classes) | Non (autre bassin — 0.0 det/frame sur requins) |

### 2.1 Précision de détection — COCO Box AP (`datasets/shark_tank_v1`, split `test` & `clean36`)

`test` = 39 images / 301 poissons (67% petits). `clean36` (`--exclude ^IMG_7100`) = 36 images / 272 poissons (71% petits), sans les 3 frames que l'ancien OBB avait vues à l'entraînement.

#### A. Détection de poissons (class-agnostic — ce qui pilote le tracking)

| Split | Modèle | fish AP ↑ | fish AP50 ↑ | fish AP75 ↑ | AP_small ↑ | AP_medium ↑ | AP_large ↑ | AR100 ↑ | AR_small ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`test`** (39 img) | Ancien Projex OBB v13 | 0.140 | **0.407** | 0.050 | 0.139 | 0.193 | 0.182 | 0.308 | 0.255 |
| **`test`** (39 img) | **Nouveau YOLO11n-seg** | **0.189 (+35%)** | 0.314 | **0.205 (×4.1)** | **0.147** | **0.276 (+43%)** | **0.408 (+124%)** | **0.506 (+64%)** | **0.387 (+52%)** |
| **`clean36`** (36 img) | Ancien Projex OBB v13 | 0.148 | **0.429** | 0.058 | **0.144** | 0.227 | 0.202 | 0.310 | 0.253 |
| **`clean36`** (36 img) | **Nouveau YOLO11n-seg** | **0.179 (+21%)** | 0.294 | **0.195 (×3.4)** | 0.143 | **0.288 (+27%)** | **0.394 (+95%)** | **0.497 (+61%)** | **0.387 (+53%)** |

#### B. Classification par espèce (`species mAP`, et classes majoritaires sur `clean36`)

| Modèle | Macro mAP (`clean36`) | Macro mAP50 | Macro AR100 | Lippu rondeau (224 GT) AP | Requin gris (23 GT) AP | Carangue (5 GT) AP | Platax (8 GT) AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ancien Projex OBB v13 | **0.155** | **0.325** | 0.233 | 0.136 | 0.306 | 0.041 | **0.235** |
| **Nouveau YOLO11n-seg** | 0.134 | 0.184 | **0.377 (+62%)** | **0.213 (+57%)** | **0.416 (+36%)** | **0.355 (×8.7)** | 0.189 |

> **Lecture honnête :**
> - Le nouveau `y11nseg_cpu60.pt` domine très nettement en **localisation précise (`fish AP` +21% à +35%, `AP75` ×3.4 à ×4.1)**, en **rappel (`AR100` +61% à +64%, `AR_small` +52%)**, et sur les **espèces bien représentées** (`Lippu rondeau` +57%, `Requin gris` +36%, `Carangue` ×8.7).
> - Son macro `species mAP` (0.134 vs 0.155) est pénalisé par les classes rarissimes à 2–4 individus dans `shark_tank_v1` (`Requin zebre` 3 GT, `Requin gris de recif` 2 GT) parce que c'est un run de smoke-test CPU (60 epochs, 129 images train). Sur `AP50` agnostique, les labels rectangles de `IMG_7102` avantagent les boîtes OBB larges à IoU 0.50, mais s'effondrent à IoU 0.75 (`0.050` vs `0.205`).

### 2.2 Suivi vidéo réel (en mode `smooth` activé)

| Clip | Modèle | Poissons visibles / frame ↑ | ID churn ↓ | Durée médiane ↑ | Gap % ↓ | Flips espèce ↓ | MaxN (espèces majeures) |
|---|---|---:|---:|---:|---:|---:|---|
| **`shark_part0`** (caméra fixe, 76 s) | Ancien Projex OBB v13 | 7.72 | 12.06 | 2.83 s | 4.17% | 4.2% | Lippu=13, Carang=3, Nourrice=3, Gris=1 |
| **`shark_part0`** (caméra fixe, 76 s) | **Nouveau YOLO11n-seg** | **13.33 (+73%)** | **10.72 (−11%)** | **3.17 s (+12%)** | **3.27% (−22%)** | **3.3% (−21%)** | **Lippu=15, Carang=5, Nourrice=4, Gris=2, Zèbre=1** |
| **`shark_test2`** (mobile, 56 s) | Ancien Projex OBB v13 | 21.59 | **12.30** | **3.65 s** | 5.75% | 6.9% | Lippu=21, Cocher=7, Carang=5, Gris=2 |
| **`shark_test2`** (mobile, 56 s) | **Nouveau YOLO11n-seg** | **26.62 (+23%)** | 13.23 | 2.68 s | **4.25% (−26%)** | **4.0% (−42%)** | **Lippu=26, Carang=6, Nourrice=4, Gris=3** |

### 2.3 Latence end-to-end (CPU Intel au repos, 1280×720 → 640, PyTorch, `eval/bench_latency.py`)

| Modèle | Tâche | p50 (ms) | p95 (ms) | FPS | détections / frame |
|---|---|---:|---:|---:|---:|
| `projex_yolo11_obb_v13.pt` *(ancien)* | OBB | **70.8** | **82.5** | **13.5** | 6.4 |
| `y11nseg_cpu60.pt` *(nouveau local)* | Seg | 97.9 | 162.0 | 9.4 | **10.0 (+56%)** |
| `best_26n_detect.pt` *(récifal)* | Detect | 66.8 | 80.1 | 14.5 | 0.8 *(autre bassin)* |
| `best_26n_seg.pt` *(récifal)* | Seg | 95.8 | 125.5 | 9.9 | 0.0 *(autre bassin)* |

Le surcoût de ~27 ms (+38%) de `y11nseg_cpu60.pt` sur CPU vient du décodage des masques de segmentation (déjà documenté dans `docs/ROADMAP.md §6.4`). Sur Raspberry Pi 5, l'export NCNN rectangulaire `384×640` ou le Hailo-8 résout ce goulot.

---

## 3. Benchmark direct sur `datasets/shark_tank_v4` (comparaison directe Ancien → Local → v4 distillé)

Avec l'ajout de `datasets/shark_tank_v4` (`val` : 76 images / 945 poissons, `test` : 56 images / 762 poissons, 100% polygones réels), nous avons mesuré en live les modèles locaux (`projex_yolo11_obb_v13.pt` et `y11nseg_cpu60.pt`) avec **exactement le même protocole** que `docs/eval_arch_v4.md` (`eval/compare_models.py --ignore-class "Non identifiee" --bootstrap 1000`, sauvegardé dans `runs/eval_v4_old_vs_new/table.md`).

> **Note d'honnêteté sur la fuite de données (leakage) :**
> Sur les 56 images de `shark_tank_v4/test`, les modèles v3 et v4 sont **100% sans fuite** (aucune des 5 vidéos n'a été vue en train). En revanche, les anciens modèles locaux avaient vu des frames de `IMG_6725`, `IMG_6726` (dans `shark_tank_v1/train`) et/ou `IMG_7100`. Nous reportons donc **trois vues** :
> 1. **`test` strictement inédit (`IMG_8119 + IMG_8120` uniquement : 24 images, 422 poissons)** — aucune vidéo vue par aucun modèle.
> 2. **`val` (`shark_tank_v4/val` : 76 images, 945 poissons, dont 60/76 issues de nouvelles vidéos 2026)** — comparaison directe avec `docs/eval_arch_v4_s1s2.md`.
> 3. **`test` complet (56 images, 762 poissons)** — comparaison complète avec la génération v3/v4 (`docs/eval_v4.md`, `docs/arch_v4.md`).

### 3.1 Sous-ensemble strictement inédit (`IMG_8119 + IMG_8120` — 24 images, 422 poissons)

| Modèle (mesuré en live) | fish AP ↑ | fish AP50 ↑ | fish AR100 ↑ | fish AP_small ↑ | species mAP ↑ | species mAP50 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Ancien `projex_yolo11_obb_v13.pt` @640 | 0.041 | 0.138 | 0.130 | 0.023 | 0.021 | 0.065 |
| **Nouveau local `y11nseg_cpu60.pt` @640** | **0.214 (×5.2)** | **0.421 (×3.1)** | **0.398 (×3.1)** | **0.130 (×5.7)** | **0.170 (×8.1)** | **0.265 (×4.1)** |

Par espèce sur `IMG_8119 + IMG_8120` (271 poissons identifiés) :
- `Lippu rondeau` (119 GT) : **0.042 → 0.185 (×4.4)**
- `Requin gris` (48 GT) : **0.011 → 0.404 (×36.7)**
- `Carang a grosse tete` (34 GT) : **0.093 → 0.410 (×4.4)**
- `Requin nourrice` (18 GT) : **0.008 → 0.172 (×21.5)**
- `Requin gris de recif` (11 GT) : **0.001 → 0.289**
- `Requin zebre` (3 GT) : **0.000 → 0.151**

### 3.2 Tableau unifié sur `shark_tank_v4` (`val` et `test`) : de l'ancien Projex au nouveau v4

| Génération / Modèle | Origine | `val` fish AP | `val` species mAP | `test` fish AP [IC 95%] | `test` fish AP50 | `test` fish AR100 | `test` AP_small | `test` species mAP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Ancien Projex OBB v13** @640 | *live ici* | 0.097 | 0.063 | 0.083\* [0.030, 0.141] *(0.041 inédit)* | 0.283 | 0.201 | 0.078 | 0.059\* *(0.021 inédit)* |
| **Nouveau local `y11nseg_cpu60`** @640 | *live ici* | 0.319 **(×3.3)** | 0.106 | 0.413\* [0.216, 0.646] *(0.214 inédit)* | 0.629\* | 0.551\* | 0.257\* | 0.320\* *(0.170 inédit)* |
| **Nouveau local `y11nseg_cpu60`** @960 | *live ici* | 0.316 **(×3.3)** | 0.094 | 0.477\* [0.331, 0.649] | 0.714\* | 0.626\* | 0.328\* | 0.354\* |
| v3 baseline `YOLO11n-seg real` @640 | `docs/eval_v4.md` | — | — | 0.320 [0.238, 0.420] | 0.533 | 0.505 | 0.190 | 0.220 |
| v3 distillé `YOLO11n-seg s2` @640 | `docs/eval_v4.md` | — | — | 0.416 [0.329, 0.523] | 0.656 | 0.560 | 0.257 | 0.301 |
| v3 distillé `YOLO11n-seg 960-s2` | `docs/eval_v4.md` | — | — | 0.462 [0.406, 0.522] | 0.689 | 0.623 | 0.330 | 0.321 |
| v4 `YOLO11n-seg @960` (`a4-y11n-960-s1`) | `docs/arch_v4.md` | 0.491 **(×5.1)** | 0.232 | 0.467 [0.390, 0.555] | 0.692 | 0.619 | 0.310 | 0.324 |
| **v4 final `YOLO11s-seg @960` (`a4-y11s-960-s1`)** | `docs/arch_v4.md` | **0.515 (×5.3)** | **0.239 (×3.8)** | **0.505 [0.430, 0.593]** | **0.735** | **0.640** | **0.329** | **0.349** |
| Teacher v4 `RF-DETR-Seg Large` (504) | `docs/arch_v4.md` | 0.505 | 0.244 | 0.503 [0.404, 0.630] | 0.755 | 0.635 | 0.330 | 0.365 |

*\* `projex_yolo11_obb_v13` et `y11nseg_cpu60` ont vu `IMG_6725/6726` (29 des 56 images de `v4/test`) lors de leur entraînement sur v13/v1 : leurs scores sur `v4/test` complet sont donc des bornes supérieures optimistes. Leurs vrais scores sans fuite sont donnés sur `IMG_8119+IMG_8120` (0.041 / 0.214) et sur `val` (0.097 / 0.319).*

### Ce que prouve ce comparatif unifié
1. **Bootstrap 1 000× sur `shark_tank_v4/val`** : `y11nseg_cpu60` bat l'ancien Projex OBB dans **100.0% des tirages** en `fish AP` (`Δ +0.224 [+0.145, +0.309]`) et **98.7%** en `species mAP`.
2. **Saut complet Ancien Projex OBB → Nouveau v4 `YOLO11s-seg @960`** :
   - Sur `val` : `fish AP` **0.097 → 0.515 (×5.3)**, `species mAP` **0.063 → 0.239 (×3.8)**.
   - Sur `test` : `fish AP` **0.083 (0.041 inédit) → 0.505 (×6.1 à ×12.3 !)**, `fish AP_small` **0.078 (0.023 inédit) → 0.329**, `species mAP` **0.059 (0.021 inédit) → 0.349 (×5.9 à ×16.6 !)**.

### Reproduire ou ajouter les poids v4 dès qu'ils sont copiés localement
```bash
.venv/Scripts/python.exe eval/benchmark_compare.py \
  --models old_projex_obb=models/projex_yolo11_obb_v13.pt \
           new_y11n_seg_640=weights/seg/y11nseg_cpu60.pt \
           v4_y11s_960=runs/train/a4-y11s-960-s1/weights/best.pt@imgsz=960 \
  --data datasets/shark_tank_v4/data.yaml \
  --videos data/videos/shark_part0.mp4 data/videos/shark_test2.mp4 \
  --stride 2 --out runs/benchmark_v4
```
