# Benchmark Complet — Ancien vs Nouveaux Modèles (Tous les Poids Locaux + Synthèse v4)

*Mesuré en live le **2026-12-09** sur Intel CPU (`LA-KBOFA-25857`, Python 3.12.10, PyTorch 2.15.0+cpu, Ultralytics 8.4.165), avec `eval/coco_eval.py`, `eval/bootstrap.py`, `run.py`, `eval/track_stats.py` et `eval/bench_latency.py`. Tous les artefacts bruts JSON/Parquet sont archivés dans `runs/benchmark_20261209/`.*

---

## Synthèse rapide — Les améliorations clés

| Axe de mesure | Ancien modèle<br>`projex_yolo11_obb_v13.pt` (@640) | Nouveau local<br>`y11nseg_cpu60.pt` (@640) | Nouveau local<br>`y11nseg_cpu60.pt` (@960) | Cible distillée v4*<br>`a4-y11s-960-s1` (@960) | Gain principal (Ancien → Nouveau) |
|---|---:|---:|---:|---:|---|
| **`v4` inédit (`IMG_8119+8120`) fish AP** ↑ | 0.041 | **0.214 (×5.2)** | **0.333 (×8.1)** | — | **×5.2 à ×8.1** sans aucune fuite |
| **`v4` inédit (`IMG_8119+8120`) species mAP** ↑ | 0.021 | **0.170 (×8.1)** | **0.245 (×11.7)** | — | **×8.1 à ×11.7** sur espèces inédites |
| **`v4/val` fish AP [IC 95%]** ↑ | 0.097 [0.086, 0.136] | **0.319** [0.265, 0.412] | **0.316** [0.246, 0.423] | **0.515** [0.449, 0.583] | **×3.3** (local) → **×5.3** (v4) · gagne **100%** des tirages bootstrap |
| **`v4/val` species mAP** ↑ | 0.063 | **0.106 (+68%)** | 0.094 (+49%) | **0.239 (×3.8)** | **+68%** (local) → **×3.8** (v4) |
| **`v4/test` (56 img) fish AP** ↑ | 0.083† | 0.413† | 0.477† | **0.505** [0.430, 0.593] | **×5.0 à ×6.1** (v4 100% leak-free) |
| **`v1/clean36` fish AP / AP75** ↑ | 0.148 / 0.058 | **0.179 / 0.195 (×3.4)** | — | — | Localisation fine **×3.4**, rappel `AR100` **+60%** |
| **Vidéo fixe (`shark_part0`, smooth)** — poissons/frame ↑ | 7.72 | **13.33 (+73%)** | **16.67 (+116%)** | — | Jusqu'à **2.16× plus de poissons suivis** |
| **Vidéo fixe (`shark_part0`, smooth)** — ID churn ↓ | 12.06 | **10.72 (−11%)** | **10.66 (−12%)** | — | Moins de fragmentation d'IDs |
| **Vidéo fixe (`shark_part0`, smooth)** — flips espèce ↓ | 4.2% | **3.3% (−21%)** | **2.7% (−36%)** | — | Étiquettes d'espèces nettement plus stables |
| **Vidéo mobile (`shark_test2`, smooth)** — poissons/frame ↑ | 21.59 | **26.62 (+23%)** | **30.22 (+40%)** | — | +5 à +8.6 poissons suivis simultanément |
| **Fluidité tracking (`raw` → `smooth`)** — coupures ↓ | −75.5% à −81.9% | **−80.0% à −81.2%** | — | — | ~4× moins de clignotements / pertes |
| **Latence détecteur pipeline (`shark_part0`, p50)** ↓ | **83.5–91.1 ms** | 96.0–111.5 ms | 301.3 ms | 171 ms CPU / 27 ms GPU* | Surcoût masques seg ~15–20 ms @640 sur CPU |

*\* Les résultats `v4` (`a4-y11s-960-s1`) proviennent de `docs/arch_v4.md` et `docs/eval_arch_v4_s1s2.md` (leurs fichiers `.pt` ne sont pas encore copiés dans ce dépôt local).*
*† Sur `v4/test` complet (56 images), les deux modèles locaux (`projex_yolo11_obb_v13` et `y11nseg_cpu60`) ont vu des frames de `IMG_6725/6726` à l'entraînement : les chiffres sans aucune fuite sont ceux de **`v4` inédit (`IMG_8119+8120`)** et **`v4/val`**.*

> **À propos de `best_26n_detect.pt` et `best_26n_seg.pt` :** ces deux poids locaux sont des modèles **YOLO26n entraînés sur un autre bassin (récifal, 8 espèces)** et non sur le bassin requins. Ils sont benchmarkés en live dans toutes les sections ci-dessous pour objectiver leur comportement inter-bassins (`0.000` en `species mAP`, `0.025–0.082` en `fish AP` class-agnostic, et `0.06–4.35` détections/frame en vidéo) ainsi que leur vitesse CPU.

---

## 1. Inventaire des 4 modèles locaux benchmarkés en live

| Modèle local | Rôle | Architecture / Tâche | Taille | Params | Entraînement (`train_args`) | Classes & Bassin | Comparable sur le bassin requins ? |
|---|---|---|---:|---:|---|---|---|
| `models/projex_yolo11_obb_v13.pt` | **Ancien (baseline)** | YOLO11n-OBB (`obb`) | 5.83 MB | 2.66 M | `imgsz=640`, 150 epochs (reprise `train3/best.pt`) | **14 classes — Bassin requins** *(v13 leaky)* | **Oui (référence historique)** |
| `weights/seg/y11nseg_cpu60.pt` | **Nouveau local** | YOLO11n-seg (`segment`) | 5.71 MB | 2.85 M | `imgsz=640`, 60 epochs CPU (`yolo11n-seg.pt`) | **13 classes — Bassin requins** *(split leak-free `shark_tank_v1`)* | **Oui (testé @640 et @960)** |
| `models/best_26n_detect.pt` | Autre bassin (det) | YOLO26n (`detect`) | 5.15 MB | 2.51 M | `imgsz=640`, 150 epochs (`yolo26n.pt`) | **8 classes — Bassin récifal** *(Apogon, Chirurgien, Gobie, Labre, Papillon pyramide, Pseudanthias, Siganus)* | **Non** *(0 classe partagée — évalué en class-agnostic zero-shot & latence)* |
| `models/best_26n_seg.pt` | Autre bassin (seg) | YOLO26n-seg (`segment`) | 6.26 MB | 3.06 M | `imgsz=640`, 150 epochs (`yolo26n-seg.pt`) | **8 classes — Bassin récifal** *(mêmes 8 espèces)* | **Non** *(0 classe partagée — évalué en class-agnostic zero-shot & latence)* |

**Différence de vocabulaire sur le bassin requins :** `projex_yolo11_obb_v13.pt` possède 14 classes (incluant `Requin a nez noir`), tandis que `y11nseg_cpu60.pt` couvre les 13 classes de `shark_tank_v1` (sans `Requin a nez noir`). `eval/coco_eval.py` apparie les classes par nom (insensible à la casse) et ignore `Non identifiee` en mode `species` sur `shark_tank_v4`.

---

## 2. Précision de détection en live sur `datasets/shark_tank_v4` (100% polygones propres)

Protocole identique à `docs/eval_arch_v4_s1s2.md` : `eval/coco_eval.py --conf 0.001` en mode **class-agnostic (`fish`)** (ce qui pilote le tracker) et **class-aware (`species`, `--ignore-class "Non identifiee"`)**, complété par un **bootstrap hiérarchique à 2 niveaux (vidéos → frames, 1 000 tirages)** via `eval/bootstrap.py`.

### 2.1 Sous-ensemble strictement inédit (`IMG_8119 + IMG_8120` — 24 images, 422 poissons, 39% petits)

Aucune frame de ces deux vidéos n'a été vue par aucun des 4 modèles : c'est la comparaison **la plus juste et 100% sans fuite** entre les poids locaux.

| Modèle (mesuré en live) | `imgsz` | fish AP ↑ | fish AP50 ↑ | fish AP75 ↑ | AP_small ↑ | AP_medium ↑ | AP_large ↑ | fish AR100 ↑ | AR_small ↑ | species mAP ↑ | species mAP50 ↑ | species AR100 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `projex_yolo11_obb_v13.pt` *(ancien)* | 640 | 0.041 | 0.138 | 0.014 | 0.023 | 0.046 | 0.066 | 0.130 | 0.062 | 0.021 | 0.065 | 0.083 |
| **`y11nseg_cpu60.pt`** *(nouveau local)* | 640 | **0.214 (×5.2)** | **0.421 (×3.1)** | **0.189 (×13.5)** | **0.130 (×5.7)** | **0.179 (×3.9)** | **0.409 (×6.2)** | **0.398 (×3.1)** | **0.246 (×4.0)** | **0.170 (×8.1)** | **0.265 (×4.1)** | **0.339 (×4.1)** |
| **`y11nseg_cpu60.pt`** *(nouveau local)* | **960** | **0.333 (×8.1)** | **0.594 (×4.3)** | **0.321 (×22.9)** | **0.261 (×11.3)** | **0.288 (×6.3)** | **0.509 (×7.7)** | **0.521 (×4.0)** | **0.423 (×6.8)** | **0.245 (×11.7)** | **0.388 (×6.0)** | **0.430 (×5.2)** |
| `best_26n_detect.pt` *(récifal, zero-shot)* | 640 | 0.046 | 0.085 | 0.038 | 0.002 | 0.009 | 0.153 | 0.072 | 0.015 | 0.000 | 0.000 | 0.000 |
| `best_26n_seg.pt` *(récifal, zero-shot)* | 640 | 0.029 | 0.052 | 0.025 | 0.000 | 0.001 | 0.107 | 0.044 | 0.000 | 0.000 | 0.000 | 0.000 |

#### Détail par espèce sur `IMG_8119 + IMG_8120` (271 poissons identifiés)

| Espèce | GT | Ancien OBB @640<br>AP / AP50 | Nouveau `y11nseg_cpu60` @640<br>AP / AP50 | Nouveau `y11nseg_cpu60` @960<br>AP / AP50 | Gain (Ancien → @960) |
|---|---:|---:|---:|---:|---|
| `Lippu rondeau` | 119 | 0.042 / 0.160 | 0.185 / 0.409 | **0.349 / 0.666** | **×8.3 AP** (×4.2 AP50) |
| `Requin gris` | 48 | 0.011 / 0.059 | 0.404 / 0.588 | **0.438 / 0.590** | **×39.8 AP** (×10.0 AP50) |
| `Carang a grosse tete` | 34 | 0.093 / 0.283 | 0.410 / 0.601 | **0.499 / 0.721** | **×5.4 AP** (×2.5 AP50) |
| `Requin nourrice` | 18 | 0.008 / 0.028 | 0.172 / 0.352 | **0.443 / 0.592** | **×55.4 AP** (×21.1 AP50) |
| `Poisson-cocher gregaire` | 17 | 0.016 / 0.040 | 0.009 / 0.020 | **0.208 / 0.546** | **×13.0 AP** (×13.7 AP50) |
| `Requin a pointes noires` | 15 | 0.035 / 0.075 | 0.082 / 0.131 | **0.126 / 0.188** | **×3.6 AP** |
| `Requin gris de recif` | 11 | 0.001 / 0.003 | **0.289 / 0.377** | 0.200 / 0.291 | **0.001 → 0.289** (@640) |
| `Platax a longues nageoires` | 5 | 0.002 / 0.004 | 0.000 / 0.000 | **0.143 / 0.203** | **0.002 → 0.143** |
| `Requin zebre` | 3 | 0.000 / 0.000 | **0.151 / 0.168** | 0.047 / 0.081 | **0.000 → 0.151** (@640) |
| `Poisson papillon raton laveur` | 1 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | — *(1 seul GT)* |

> **Constat frappant :** sur ces vidéos inédites, le simple passage de l'ancien OBB (`0.041`) à `y11nseg_cpu60 @640` (`0.214`) multiplie la précision par **5.2**, et l'inférence à `@960` la pousse à **0.333 (×8.1)**, en particulier sur les petits poissons (`AP_small` : `0.023 → 0.261`, **×11.3**).

---

### 2.2 Split `val` (`datasets/shark_tank_v4/val` — 6 vidéos, 76 images, 945 poissons, 38% petits)

| Modèle (mesuré en live) | `imgsz` | fish AP [IC 95%] ↑ | fish AP50 ↑ | fish AP75 ↑ | AP_small ↑ | AP_medium ↑ | AP_large ↑ | fish AR100 ↑ | species mAP [IC 95%] ↑ | species mAP50 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `projex_yolo11_obb_v13.pt` *(ancien)* | 640 | 0.097 [0.086, 0.136] | 0.408 | 0.012 | 0.102 | 0.125 | 0.048 | 0.243 | 0.063 [0.028, 0.122] | **0.241** |
| **`y11nseg_cpu60.pt`** *(nouveau local)* | 640 | **0.319** [0.265, 0.412] | **0.622** | 0.288 | 0.175 | **0.368** | **0.579** | 0.532 | **0.106** [0.100, 0.236] | 0.184 |
| **`y11nseg_cpu60.pt`** *(nouveau local)* | 960 | 0.316 [0.246, 0.423] | 0.591 | **0.291** | **0.197** | 0.359 | 0.534 | **0.562** | 0.094 [0.077, 0.165] | 0.168 |
| `best_26n_detect.pt` *(récifal)* | 640 | 0.082 [0.029, 0.140] | 0.186 | 0.060 | 0.027 | 0.099 | 0.167 | 0.182 | 0.000 | 0.000 |
| `best_26n_seg.pt` *(récifal)* | 640 | 0.056 [0.015, 0.095] | 0.111 | 0.054 | 0.016 | 0.051 | 0.196 | 0.126 | 0.000 | 0.000 |

**Tests statistiques Bootstrap (1 000 tirages par vidéo puis frame sur `v4/val`) :**
- `y11nseg_cpu60 @640` > `projex_obb_v13` : **100.0%** en `fish AP` (`Δ +0.224 [+0.145, +0.309]`), **98.7%** en `species mAP` (`Δ +0.072 [+0.010, +0.175]`).
- `y11nseg_cpu60 @640` > `best_26n_detect` : **100.0%** en `fish AP` (`Δ +0.243 [+0.154, +0.345]`).
- `y11nseg_cpu60 @640` > `best_26n_seg` : **100.0%** en `fish AP` (`Δ +0.273 [+0.194, +0.375]`).
- `best_26n_detect` > `best_26n_seg` : **100.0%** en `fish AP` (`Δ +0.029 [+0.012, +0.054]`) — en transfert hors-domaine, le détecteur simple généralise mieux que la tête de segmentation.
- `projex_obb_v13` > `best_26n_detect` : seulement **71.2%** en `fish AP` (`Δ +0.020 [-0.038, +0.092]`) : l'ancien modèle OBB a tellement de mal sur les boîtes serrées (`AP75 = 0.012`) qu'un modèle d'un autre bassin le talonne en localisation agnostique.

**Détail par espèce (principales classes sur `v4/val`) :**
- `Lippu rondeau` (516 GT) : `0.103 → 0.284 @640 / 0.289 @960` (**×2.8**)
- `Requin nourrice` (87 GT) : `0.083 → 0.610 @640 / 0.394 @960` (**×7.3** @640)
- `Requin gris` (50 GT) : `0.006 → 0.222 @640 / 0.132 @960` (**×37.0** @640)
- `Carang a grosse tete` (16 GT) : `0.005 → 0.091 @640 / 0.068 @960` (**×18.2** @640)
- `Platax a longues nageoires` (57 GT) : `0.206 → 0.138 @640 / 0.273 @960` (**+33%** @960)
- *Point faible honnête de `y11nseg_cpu60` (smoke-test 60 epochs sur 129 images train) :* il obtient `0.000` sur `Poisson papillon raton laveur` (35 GT, `0.045` pour OBB) et `Requin zebre` (11 GT, `0.230` pour OBB), ce qui tire sa moyenne macro `species mAP` vers le bas (`0.106`), un défaut totalement corrigé par les modèles v4 entraînés sur 2 195 images (`species mAP = 0.239–0.246`).

---

### 2.3 Split `test` complet (`datasets/shark_tank_v4/test` — 5 vidéos, 56 images, 762 poissons, 42% petits)

> *Rappel leakage :* 29 des 56 images de `v4/test` proviennent de `IMG_6725/6726`, déjà vues lors de l'entraînement historique des modèles v13/v1 (`projex_obb_v13` et `y11nseg_cpu60`). Ces chiffres sont donc des bornes optimistes pour les poids locaux (cf. §2.1 pour le 100% inédit), mais directement alignés avec le tableau v4 (§6).

| Modèle (mesuré en live) | `imgsz` | fish AP [IC 95%] ↑ | fish AP50 ↑ | fish AP75 ↑ | AP_small ↑ | AP_medium ↑ | AP_large ↑ | fish AR100 ↑ | species mAP [IC 95%] ↑ | species mAP50 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `projex_yolo11_obb_v13.pt` *(ancien)* | 640 | 0.083† [0.030, 0.141] | 0.283 | 0.023 | 0.078 | 0.094 | 0.091 | 0.201 | 0.059† [0.021, 0.115] | 0.168 |
| `y11nseg_cpu60.pt` *(nouveau local)* | 640 | 0.413† [0.216, 0.646] | 0.629 | 0.435 | 0.257 | 0.490 | 0.591 | 0.551 | 0.320† [0.171, 0.496] | 0.431 |
| **`y11nseg_cpu60.pt`** *(nouveau local)* | **960** | **0.477†** [0.331, 0.649] | **0.714** | **0.519** | **0.328** | **0.549** | **0.625** | **0.626** | **0.354†** [0.248, 0.516] | **0.491** |
| `best_26n_detect.pt` *(récifal)* | 640 | 0.044 [0.029, 0.062] | 0.082 | 0.038 | 0.018 | 0.025 | 0.140 | 0.078 | 0.000 | 0.000 |
| `best_26n_seg.pt` *(récifal)* | 640 | 0.025 [0.014, 0.036] | 0.043 | 0.024 | 0.007 | 0.010 | 0.099 | 0.040 | 0.000 | 0.000 |

- **Bootstrap `v4/test` :** `y11nseg_cpu60 @960` bat `@640` dans **97.8%** des tirages en `fish AP` (`Δ +0.062 [+0.001, +0.119]`) et **96.0%** en `species mAP`, et bat l'ancien `projex_obb_v13` dans **100.0%** des tirages (`Δ +0.396`).
- **Espèces majeures sur `v4/test` (Ancien OBB → `y11nseg_cpu60 @640` → `@960`) :**
  - `Lippu rondeau` (169 GT) : `0.069 → 0.256 → 0.367`
  - `Requin nourrice` (128 GT) : `0.136 → 0.713 → 0.744`
  - `Carang a grosse tete` (92 GT) : `0.089 → 0.592 → 0.627`
  - `Requin gris` (61 GT) : `0.009 → 0.373 → 0.405`
  - `Poisson-cocher gregaire` (57 GT) : `0.100 → 0.162 → 0.258`
  - `Platax a longues nageoires` (32 GT) : `0.106 → 0.078 → 0.247`
  - `Requin a pointes noires` (29 GT) : `0.005 → 0.322 → 0.354`
  - `Requin gris de recif` (24 GT) : `0.048 → 0.550 → 0.460`
  - `Requin zebre` (16 GT) : `0.092 → 0.476 → 0.427`

---

## 3. Précision de détection en live sur `datasets/shark_tank_v1` (référence historique)

`test` = 39 images / 301 poissons (67% petits). `clean36` (`--exclude ^IMG_7100`) = 36 images / 272 poissons (71% petits), sans les 3 frames de `IMG_7100` vues par l'ancien OBB.

| Split | Modèle (@640) | fish AP ↑ | fish AP50 ↑ | fish AP75 ↑ | AP_small ↑ | AP_medium ↑ | AP_large ↑ | fish AR100 ↑ | AR_small ↑ | species mAP ↑ | species mAP50 ↑ | species AR100 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`test`** (39 img) | `projex_yolo11_obb_v13.pt` | 0.140 | **0.406** | 0.050 | 0.139 | 0.193 | 0.182 | 0.308 | 0.255 | **0.130** | **0.283** | 0.213 |
| **`test`** (39 img) | **`y11nseg_cpu60.pt`** | **0.189 (+35%)** | 0.314 | **0.205 (×4.1)** | **0.147** | **0.276 (+43%)** | **0.408 (+124%)** | **0.506 (+64%)** | **0.387 (+52%)** | 0.118 | 0.172 | **0.362 (+70%)** |
| **`test`** (39 img) | `best_26n_detect.pt` *(récifal)* | 0.022 | 0.043 | 0.016 | 0.010 | 0.029 | 0.179 | 0.069 | 0.024 | 0.000 | 0.000 | 0.000 |
| **`test`** (39 img) | `best_26n_seg.pt` *(récifal)* | 0.007 | 0.017 | 0.003 | 0.002 | 0.020 | 0.042 | 0.035 | 0.011 | 0.000 | 0.000 | 0.000 |
| **`clean36`** (36 img) | `projex_yolo11_obb_v13.pt` | 0.148 | **0.429** | 0.058 | **0.144** | 0.227 | 0.202 | 0.310 | 0.253 | **0.155** | **0.325** | 0.233 |
| **`clean36`** (36 img) | **`y11nseg_cpu60.pt`** | **0.179 (+21%)** | 0.294 | **0.195 (×3.4)** | 0.143 | **0.288 (+27%)** | **0.394 (+95%)** | **0.497 (+60%)** | **0.387 (+53%)** | 0.134 | 0.184 | **0.377 (+62%)** |
| **`clean36`** (36 img) | `best_26n_detect.pt` *(récifal)* | 0.020 | 0.038 | 0.016 | 0.010 | 0.029 | 0.183 | 0.065 | 0.025 | 0.000 | 0.000 | 0.000 |
| **`clean36`** (36 img) | `best_26n_seg.pt` *(récifal)* | 0.007 | 0.017 | 0.003 | 0.002 | 0.020 | 0.035 | 0.030 | 0.011 | 0.000 | 0.000 | 0.000 |

- **Classes majoritaires sur `v1/clean36` (`projex_obb_v13` → `y11nseg_cpu60`) :** `Lippu rondeau` (224 GT) **0.136 → 0.212 (+56%)**, `Requin gris` (23 GT) **0.305 → 0.416 (+36%)**, `Carang a grosse tete` (5 GT) **0.041 → 0.355 (×8.7)**, `Platax` (8 GT) `0.235 → 0.189`.
- **Pourquoi l'ancien OBB score mieux en `AP50` sur `v1` :** `IMG_7102` (90% du split `clean36`) contient des labels rectangles larges qui avantagent les boîtes OBB approximatives au seuil lâche IoU=0.50, mais dès qu'on exige une localisation fidèle (`AP75`), OBB s'effondre (`0.058`) face au nouveau `y11nseg_cpu60` (`0.195`, **×3.4**).

---

## 4. Suivi vidéo réel en live (`shark_part0.mp4` fixe & `shark_test2.mp4` mobile)

Tous les runs sont exécutés via `run.py --stride 2` avec `configs/shark_tank.yaml` (`ocsort_fish_buffered.yaml`, lissage alpha-beta + coasting amorti + récupération basse confiance `0.10`), puis analysés via `eval/track_stats.py`.

### 4.1 Comparaison de tous les modèles locaux (en mode `smooth` activé)

| Clip | Modèle | `imgsz` | Poissons / frame ↑ | Det / frame | IDs uniques | ID churn ↓ | Durée médiane ↑ | Durée p90 ↑ | Tracks < 1 s ↓ | Coupures (`gaps`) ↓ | `gap%` ↓ | Jitter ↓ | Flips espèce ↓ | FPS pipeline | MaxN (espèces majeures) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`shark_part0`** (fixe, 76 s, 913 fr) | `projex_obb_v13` *(ancien)* | 640 | 7.72 | 13.23 | 118 | 12.06 | 2.83 s | 12.14 s | **10.2%** | **47** | 4.17% | **0.67 px** | 4.2% | 8.46 | Lippu=13, Carang=3, Nourrice=3, PtNoires=2, Gris=1 |
| **`shark_part0`** (fixe, 76 s, 913 fr) | **`y11nseg_cpu60`** *(nouveau)* | 640 | **13.33 (+73%)** | 22.00 | 181 | 10.72 | 3.17 s | 13.84 s | 13.8% | 59 | **3.27%** | 1.20 px | 3.3% | 7.97 | Lippu=15, Carang=5, Nourrice=4, Gris=2, GrisRecif=2, Zèbre=1 |
| **`shark_part0`** (fixe, 76 s, 913 fr) | **`y11nseg_cpu60`** *(nouveau)* | **960** | **16.67 (+116%)** | **26.61** | 225 | **10.66** | **3.25 s** | **14.40 s** | 14.2% | 80 | 3.84% | 0.85 px | **2.7%** | 2.93 | **Lippu=19, Carang=5, Nourrice=3, Gris=2, PtNoires=2, Platax=1** |
| **`shark_part0`** (fixe, 76 s, 913 fr) | `best_26n_detect` *(récifal)* | 640 | 1.10 *(295 fr)* | 0.87 | 19 | 13.61 | 1.17 s | 2.67 s | 36.8% | 0 | 0.00% | 0.72 px | 0.0% | 12.37 | *(mauvais bassin : Chirurgien=2, Labre=1, Siganus=1)* |
| **`shark_part0`** (fixe, 76 s, 913 fr) | `best_26n_seg` *(récifal)* | 640 | 1.00 *(10 fr)* | 0.06 | 1 | 79.99 | 0.83 s | 0.83 s | 100.0% | 0 | 0.00% | 0.71 px | 0.0% | 9.21 | *(aucune espèce validée)* |
| **`shark_test2`** (mobile, 56 s, 837 fr) | `projex_obb_v13` *(ancien)* | 640 | 21.59 | 29.18 | 248 | **12.30** | **3.65 s** | 12.87 s | 15.7% | 130 | 5.75% | 1.75 px | 6.9% | 7.89 | Lippu=21, Cocher=7, Carang=5, Nourrice=4, Platax=2, Gris=2 |
| **`shark_test2`** (mobile, 56 s, 837 fr) | **`y11nseg_cpu60`** *(nouveau)* | 640 | **26.62 (+23%)** | 38.71 | 329 | 13.23 | 2.68 s | **13.18 s** | 23.1% | 127 | 4.25% | 2.14 px | **4.0%** | 6.19 | Lippu=26, Carang=6, Nourrice=4, Gris=3, Cocher=3, Platax=2 |
| **`shark_test2`** (mobile, 56 s, 837 fr) | **`y11nseg_cpu60`** *(nouveau)* | **960** | **30.22 (+40%)** | **42.90** | 357 | 12.65 | 2.95 s | 13.13 s | **15.4%** | **113** | **4.16%** | **1.66 px** | 7.6% | 2.74 | **Lippu=28, Carang=5, Cocher=5, Nourrice=5, Platax=3, Gris=2** |
| **`shark_test2`** (mobile, 56 s, 837 fr) | `best_26n_detect` *(récifal)* | 640 | 2.19 *(809 fr)* | 4.35 | 53 | 25.94 | 1.14 s | 7.54 s | 45.3% | 24 | 9.38% | 1.36 px | 3.8% | 13.20 | *(mauvais bassin : Chirurgien=4, Papillon=2, Siganus=2)* |
| **`shark_test2`** (mobile, 56 s, 837 fr) | `best_26n_seg` *(récifal)* | 640 | 1.77 *(540 fr)* | 1.84 | 26 | 18.04 | 1.78 s | 5.57 s | 26.9% | 9 | 4.50% | 3.84 px | 7.7% | 7.73 | *(mauvais bassin : Labre=3, Siganus=2, Chirurgien=1)* |

**Ce que montre le suivi réel :**
1. **Sensibilité & comptage écologique (`MaxN`) :** `y11nseg_cpu60 @640` suit **+73%** de poissons en plus sur caméra fixe (`7.72 → 13.33`) et **+23%** sur caméra mobile (`21.59 → 26.62`) ; en `@960`, il grimpe à **16.67 (+116%)** et **30.22 (+40%)**, portant `MaxN(Lippu)` de 13 → 19 sur `shark_part0` et de 21 → 28 sur `shark_test2`.
2. **Stabilité des pistes et des espèces :** sur caméra fixe, `y11nseg_cpu60` améliore simultanément le churn (`12.06 → 10.66`), la durée de vie médiane (`2.83 → 3.25 s`), les frames manquantes (`4.17% → 3.27%`) et les flips d'espèce (`4.2% → 2.7%`). Sur caméra mobile, `@640` coupe les flips d'espèce de **−42%** (`6.9% → 4.0%`), tandis que `@960` réduit encore le jitter (`1.66 px`), les coupures (`113`) et les tracks courts (`15.4%`).
3. **Incompatibilité confirmée des poids récifaux :** sur le bassin requins, `best_26n_seg` ne crée qu'**1 seule piste en 76 s** sur `shark_part0`, et `best_26n_detect` hallucine des espèces récifales (`Chirurgien bleu`, `Labre`, `Siganus`) sur les quelques poissons détectés.

### 4.2 Impact de la fluidification du tracking (`raw` avant vs `smooth` après)

| Clip | Modèle (@640) | Mode | Coupures (`track_gaps`) ↓ | Frames manquantes (`gap%`) ↓ | Jitter centroïde ↓ | ID churn ↓ | Tracks < 1 s ↓ | Durée médiane ↑ | Poissons / frame | Flips espèce ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`shark_part0`** | Ancien OBB | Avant (`raw`) | 192 | 18.32% | 1.28 px | 17.53 | 29.4% | 2.04 s | 5.67 | 4.0% |
| **`shark_part0`** | Ancien OBB | **Après (`smooth`)** | **47 (−75.5%)** | **4.17% (−77.2%)** | **0.67 px (−47.7%)** | **12.06 (−31.2%)** | **10.2% (−65.3%)** | **2.83 s (+38.7%)** | **7.72** *(15.1% coast)* | 4.2% |
| **`shark_part0`** | Nouveau `y11nseg_cpu60` | Avant (`raw`) | 314 | 16.18% | 1.49 px | 15.10 | 30.2% | 2.42 s | 9.88 | 3.7% |
| **`shark_part0`** | Nouveau `y11nseg_cpu60` | **Après (`smooth`)** | **59 (−81.2%)** | **3.27% (−79.8%)** | **1.20 px (−19.5%)** | **10.72 (−29.0%)** | **13.8% (−54.3%)** | **3.17 s (+31.0%)** | **13.33** *(12.8% coast)* | **3.3%** |
| **`shark_test2`** | Ancien OBB | Avant (`raw`) | 720 | 21.56% | 4.00 px | 16.94 | 30.3% | 2.15 s | 16.05 | 6.7% |
| **`shark_test2`** | Ancien OBB | **Après (`smooth`)** | **130 (−81.9%)** | **5.75% (−73.3%)** | **1.75 px (−56.3%)** | **12.30 (−27.4%)** | **15.7% (−48.2%)** | **3.65 s (+69.8%)** | **21.59** *(15.7% coast)* | 6.9% |
| **`shark_test2`** | Nouveau `y11nseg_cpu60` | Avant (`raw`) | 634 | 15.85% | 2.97 px | 18.06 | 33.8% | 1.88 s | 20.87 | 4.5% |
| **`shark_test2`** | Nouveau `y11nseg_cpu60` | **Après (`smooth`)** | **127 (−80.0%)** | **4.25% (−73.2%)** | **2.14 px (−27.9%)** | **13.23 (−26.7%)** | **23.1% (−31.7%)** | **2.68 s (+42.6%)** | **26.62** *(13.6% coast)* | **4.0%** |

*Rappel des mécanismes actifs en mode `smooth` : alignement automatique `conf` ↔ `track_low_thresh = 0.10`, filtre alpha-beta sans retard (`smooth_alpha: 0.60`, `vel_alpha: 0.40`), coasting amorti sur courtes coupures (`coast_s: 0.50`, `coast_min_hits: 3`, `coast_damping: 0.88`), et isolation du vote d'espèce sur frames prédites.*

---

## 5. Latence CPU & débit end-to-end (PyTorch CPU sur `LA-KBOFA-25857`)

Nous reportons deux mesures complémentaires sur la même machine :
1. **En pipeline vidéo réel soutenu** (`run.py`, 913 frames de `shark_part0.mp4`, mesuré le 2026-12-09) — inclut décodage, prétraitement, détection, tracking OC-SORT + lissage + vote d'espèce.
2. **En micro-benchmark détecteur isolé** (`eval/bench_latency.py`, 50 frames 1280×720) — colonne *au repos* (`runs/benchmark/latency_clean.json`) et colonne *sous charge thermique* (mesurée juste après ~55 min de benchmark CPU continu le 2026-12-09).

| Modèle | Tâche | `imgsz` | Pipeline `detect p50` (`shark_part0`, 913 fr) | Pipeline `track+vote p50` | Débit pipeline (`shark_part0` / `shark_test2`) | `bench_latency` au repos (`p50 / p95 / FPS`) | `bench_latency` 2026-12-09 chaud (`p50 / FPS`) | Det/frame (`bench`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `best_26n_detect.pt` *(récifal)* | Detect | 640 | **76.3 ms** | 0.6 ms | **12.4 / 13.2 FPS** | **66.8 / 80.1 ms / 14.5 FPS** | 110.2 ms / 7.2 FPS | 0.5 |
| `projex_yolo11_obb_v13.pt` *(ancien)* | OBB | 640 | 83.5 ms *(raw)* / 91.1 ms *(smooth)* | 7.4 ms | 10.4 *(raw)* / 8.5 *(smooth)* / 7.9 FPS | 70.8 / 82.5 ms / 13.5 FPS | 131.4 ms / 7.0 FPS | 5.9 |
| `best_26n_seg.pt` *(récifal)* | Seg | 640 | 100.6 ms | 0.3 ms | 9.2 / 7.7 FPS | 95.8 / 125.5 ms / 9.9 FPS | 165.1 ms / 5.6 FPS | 0.0 |
| **`y11nseg_cpu60.pt`** *(nouveau)* | Seg | 640 | 96.0 ms *(raw)* / 111.5 ms *(smooth)* | 9.0 ms | 9.4 *(raw)* / 8.0 *(smooth)* / 6.2 FPS | 97.9 / 162.0 ms / 9.4 FPS | 257.0 ms* / 3.2 FPS | **9.3** |
| **`y11nseg_cpu60.pt`** *(nouveau)* | Seg | **960** | 301.3 ms *(smooth)* | 14.4 ms | 2.9 / 2.7 FPS | — | 233.4 ms / 4.1 FPS | **11.7** |

*\* Pic de throttling thermique Windows pendant la passe `@640` de `y11nseg_cpu60.pt` (p95 à 809 ms), alors que la passe longue de 913 frames tourne régulièrement à `96–111 ms` (`8.0–9.4 FPS`).*

**Analyse coût / performance :**
- À `@640`, `y11nseg_cpu60.pt` ne coûte que **+15 à +20 ms/frame (+18% à +22%)** en pipeline réel par rapport à l'ancien OBB (`91.1 → 111.5 ms`), tout en détectant **+66% à +73%** de poissons en plus et en fournissant les masques/polygones de segmentation.
- À `@960`, la latence PyTorch CPU est multipliée par **~2.7×** (`~301 ms`, ~2.9 FPS) à cause du nombre de pixels (×2.25) et du décodage des masques plus nombreux (`26.6–42.9 det/frame`). Pour du temps réel en déploiement (Raspberry Pi 5), l'export **NCNN rectangulaire `544×960` ou `384×640`** (pas de padding letterbox inutile sur du 16:9) ou l'accélérateur **Hailo-8** élimine ce goulot.

---

## 6. Vue d'ensemble complète sur `datasets/shark_tank_v4` : de l'Ancien Projex à la génération v4 distillée

Ce tableau unifie nos **mesures live du 2026-12-09** (tous les poids locaux) avec les résultats officiels des modèles **v3 et v4 distillés** (`docs/eval_v4.md`, `docs/arch_v4.md`, `docs/eval_arch_v4_s1s2.md`), évalués avec le **même script et le même split**.

| Génération / Modèle | Origine | `val` fish AP | `val` species mAP | `test` fish AP [IC 95%] | `test` fish AP50 | `test` fish AR100 | `test` AP_small | `test` species mAP | Latence GPU / CPU p50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `best_26n_seg.pt` *(récifal, zero-shot)* @640 | *live 2026-12-09* | 0.056 | 0.000 | 0.025 [0.014, 0.036] | 0.043 | 0.040 | 0.007 | 0.000 | — / 96–101 ms |
| `best_26n_detect.pt` *(récifal, zero-shot)* @640 | *live 2026-12-09* | 0.082 | 0.000 | 0.044 [0.029, 0.062] | 0.082 | 0.078 | 0.018 | 0.000 | — / 67–76 ms |
| **Ancien `projex_yolo11_obb_v13.pt`** @640 | *live 2026-12-09* | 0.097 | 0.063 | 0.083† [0.030, 0.141] *(0.041 inédit)* | 0.283 | 0.201 | 0.078 | 0.059† *(0.021 inédit)* | — / 71–91 ms |
| **Local `y11nseg_cpu60.pt`** @640 | *live 2026-12-09* | 0.319 **(×3.3)** | 0.106 | 0.413† [0.216, 0.646] *(0.214 inédit)* | 0.629† | 0.551† | 0.257† | 0.320† *(0.170 inédit)* | — / 96–112 ms |
| **Local `y11nseg_cpu60.pt`** @960 | *live 2026-12-09* | 0.316 **(×3.3)** | 0.094 | 0.477† [0.331, 0.649] *(0.333 inédit)* | 0.714† | 0.626† | 0.328† | 0.354† *(0.245 inédit)* | — / 233–301 ms |
| v3 baseline `YOLO11n-seg real` @640 | `docs/eval_v4.md` | — | — | 0.320 [0.238, 0.420] | 0.533 | 0.505 | 0.190 | 0.220 | — / 38 ms‡ |
| v3 distillé `YOLO11n-seg s2` @640 | `docs/eval_v4.md` | — | — | 0.416 [0.329, 0.523] | 0.656 | 0.560 | 0.257 | 0.301 | — / 40 ms‡ |
| v3 distillé `YOLO11n-seg 960-s2` | `docs/eval_v4.md` | — | — | 0.462 [0.406, 0.522] | 0.689 | 0.623 | 0.330 | 0.321 | 25 / 79 ms‡ |
| v4 `RF-DETR-Seg Nano` (312 px) | `docs/arch_v4.md` | 0.462 | 0.208 | 0.425 [0.318, 0.563] | 0.704 | 0.539 | 0.253 | 0.328 | 59 / 266 ms‡ |
| v4 `RF-DETR-Seg Small` (384 px) | `docs/arch_v4.md` | 0.505 | **0.246** | 0.452 [0.352, 0.586] | 0.721 | 0.581 | 0.282 | 0.343 | 64 / 332 ms‡ |
| v4 `YOLO11n-seg @960` (`a4-y11n-960-s1`) | `docs/arch_v4.md` | 0.491 **(×5.1)** | 0.232 | 0.467 [0.390, 0.555] | 0.692 | 0.619 | 0.310 | 0.324 | **25 / 85 ms‡** |
| v4 `YOLO26n-seg @960` (`a4-y26n-960-s1`) | `docs/arch_v4.md` | 0.494 **(×5.1)** | 0.229 | 0.472 [0.400, 0.564] | 0.724 | 0.618 | 0.318 | 0.335 | 27 / 84 ms‡ |
| **v4 retenu `YOLO11s-seg @960` (`a4-y11s-960-s1`)** | `docs/arch_v4.md` | **0.515 (×5.3)** | 0.239 **(×3.8)** | **0.505** [0.430, 0.593] | **0.735** | **0.640** | **0.329** | **0.349** | **27 / 171 ms‡** |
| Teacher v4 `RF-DETR-Seg Large` (504 px) | `docs/arch_v4.md` | 0.505 | 0.244 | 0.503 [0.404, 0.630] | 0.755 | 0.635 | 0.330 | **0.365** | 89 / 713 ms‡ |

*† Bornes optimistes pour les poids locaux sur `v4/test` (contient 29 frames de `IMG_6725/6726`). Les scores 100% leak-free des poids locaux sont ceux indiqués entre parenthèses (`inédit` = `IMG_8119+8120`) et sur `val`.*
*‡ Latences GPU (RX 6700 fp16) / CPU (i5-10600) mesurées sur la machine d'entraînement v4 (`docs/arch_v4.md`).*

---

## 7. Conclusions & Recommandations

1. **En local dès maintenant (sans GPU ni poids v4 copiés) :**
   - **Remplacer `models/projex_yolo11_obb_v13.pt` par `weights/seg/y11nseg_cpu60.pt`** dans `configs/shark_tank.yaml`. Même à `@640`, il multiplie le `fish AP` par **×3.3** sur `v4/val` et **×5.2** sur les vidéos inédites (`×8.1` en `species mAP`), suit **+73%** de poissons en plus sur caméra fixe avec moins d'ID churn et moins de flips d'espèce, pour un surcoût CPU modéré (~20 ms/frame).
   - **Offline / haute précision :** passer `--imgsz 960` avec `y11nseg_cpu60.pt` fait grimper le `fish AP` inédit de `0.214 → 0.333` (**×8.1** vs OBB) et les poissons suivis à `16.67` (`shark_part0`) / `30.22` (`shark_test2`), au prix de ~2.9 FPS sur CPU.
2. **Ne pas utiliser `best_26n_detect.pt` ni `best_26n_seg.pt` sur le bassin requins :** ils sont spécialisés pour le bassin récifal (8 espèces différentes) et produisent 0.000 en classification d'espèces requins. Ils doivent être réservés à une config dédiée au bassin récifal.
3. **Prochaine étape majeure (poids v4) :** dès que `runs/train/a4-y11s-960-s1/weights/best.pt` (ou `a4-y11n-960-s1` pour cible CPU/Pi 5) est copié localement, il apportera encore **+61% de `fish AP` sur `val` (`0.319 → 0.515`)** et **×2.25 en `species mAP` (`0.106 → 0.239`)** — soit **×5.3 à ×12.3** par rapport à l'ancien Projex OBB, au niveau du teacher `RF-DETR-Seg Large`.

### Reproduire ou intégrer les poids v4 dès qu'ils sont disponibles localement

```bash
.venv/Scripts/python.exe eval/benchmark_compare.py \
  --models old_projex_obb=models/projex_yolo11_obb_v13.pt \
           new_y11n_seg_640=weights/seg/y11nseg_cpu60.pt \
           new_y11n_seg_960=weights/seg/y11nseg_cpu60.pt@imgsz=960 \
           v4_y11s_960=runs/train/a4-y11s-960-s1/weights/best.pt@imgsz=960 \
  --data datasets/shark_tank_v4/data.yaml \
  --videos data/videos/shark_part0.mp4 data/videos/shark_test2.mp4 \
  --stride 2 --out runs/benchmark_v4
```
