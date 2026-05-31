import os
import shutil
import random

# ===== CHEMINS SOURCE ==s===
# Dossier où se trouvent TOUTES les images + annotations mélangées
SOURCE_DIR = r"C:\Users\romai\tire_wear_indicator\datasets\image_balanced"

# ===== CHEMINS DESTINATION =====
TRAIN_IMG = r"C:\Users\romai\tire_wear_indicator\datasets\train\images"
TRAIN_XML = r"C:\Users\romai\tire_wear_indicator\datasets\train\annotations"

VAL_IMG = r"C:\Users\romai\tire_wear_indicator\datasets\val\images"
VAL_XML = r"C:\Users\romai\tire_wear_indicator\datasets\val\annotations"

# Pourcentage train/val (80/20)
SPLIT = 0.8

# ===== Création des dossiers =====
for d in [TRAIN_IMG, TRAIN_XML, VAL_IMG, VAL_XML]:
    os.makedirs(d, exist_ok=True)

# ===== Récupération de toutes les images =====
files = [f for f in os.listdir(SOURCE_DIR) if f.lower().endswith(".jpg")]
random.shuffle(files)

train_count = int(len(files) * SPLIT)
train_files = files[:train_count]
val_files = files[train_count:]

def copy_pairs(file_list, img_dest, xml_dest):
    for img in file_list:
        xml = img.replace(".jpg", ".xml")
        src_img = os.path.join(SOURCE_DIR, img)
        src_xml = os.path.join(SOURCE_DIR, xml)

        if not os.path.exists(src_xml):
            print(f" XML manquant pour : {img}")
            continue

        shutil.copy(src_img, img_dest)
        shutil.copy(src_xml, xml_dest)

# ===== Copie des fichiers =====
copy_pairs(train_files, TRAIN_IMG, TRAIN_XML)
copy_pairs(val_files, VAL_IMG, VAL_XML)

print(f"Train : {len(train_files)} images")
print(f"Val   : {len(val_files)} images")
print("Dataset successfully split!")
