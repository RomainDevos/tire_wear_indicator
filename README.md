# Tire Wear Indicator Detection

Projet étudiant de détection automatique de l'usure des pneumatiques par vision par ordinateur.  
L'objectif est de classifier le niveau d'usure des témoins de pneus à partir d'images, en utilisant des modèles de détection d'objets.

---

## Problème

Les témoins d'usure sont des repères physiques intégrés dans les rainures d'un pneu. Lorsqu'ils affleurent la surface, le pneu doit être changé. Ce projet automatise leur lecture en détectant et classifiant le niveau d'usure visible sur photo.

**8 classes détectées :** `temoin:0` · `temoin:25` · `temoin:50` · `temoin:75` · `temoin:80` · `temoin:90` · `temoin:95` · `temoin:100`

---

## Résultats

| Modèle | mAP@50 | mAP@50-95 |
|---|---|---|
| SSD300 VGG16 — initial | 80.3% | 56.7% |
| SSD300 VGG16 — data augmentation | 93.4% | 69.1% |
| YOLOv11 — 50 epochs | **97.9%** | **76.2%** |

Les poids entraînés et les résultats détaillés se trouvent dans `models/`.

---

## Structure du projet

```
tire_wear_detector/
├── datasets/               # Chargement et préparation des données
│   ├── dataset.py          # TemoinVOCDataset (format VOC/XML, classes fixes)
│   ├── usure_dataset.py    # UsureDataset (format VOC/XML, classes auto-découvertes)
│   ├── coco_dataset.py     # COCODataset (pré-entraînement)
│   ├── data_augmentations.py
│   ├── analysis.py / analysis_data_aug.py
│   └── split_datasets.py / check_annotations.py / fix_xml_names.py ...
│
├── models/
│   ├── model.py            # FasterRCNN ResNet50 FPN
│   ├── ssd_utils.py        # SSD300 VGG16 (build, predict, visualize)
│   ├── model_initial/      # SSD entraîné sans augmentation + résultats
│   ├── model_data_augmented/ # SSD entraîné avec augmentation + résultats
│   └── model_yolo/         # YOLOv8 / YOLO11 + résultats (run1, run12)
│
├── training/
│   ├── train_eval.py       # Boucles d'entraînement et validation (module réutilisable)
│   ├── train.py            # Script standalone FasterRCNN (point d'entrée)
│   └── metrics.py          # mAP COCO, AUPRC
│
├── scripts/                # Notebooks de création des splits dataset
├── data_aug/               # Listes des images train/val/test
└── main.py                 # Pipeline complet SSD (COCO + Usure)
```

---

## Installation

```bash
git clone https://github.com/RomainDevos/tire_wear_indicator.git
cd tire_wear_indicator
pip install -r requirements.txt
```

> **Note :** Les images du dataset ne sont pas incluses dans le repo (trop volumineuses).  
> Placer les données dans `datasets/train/`, `datasets/val/` et `datasets/image_balanced/`.

---

## Utilisation

**Entraînement SSD (pipeline complet) :**
```bash
python main.py
```

**Entraînement FasterRCNN standalone :**
```bash
python training/train.py
```

---

## Technologies

- Python 3.12
- PyTorch 2.5 · TorchVision 0.20
- Albumentations · pycocotools
- Ultralytics YOLO
- TensorBoard
