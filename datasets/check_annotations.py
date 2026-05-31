import os
import xml.etree.ElementTree as ET

IMG_DIR = r"C:\Users\romai\tire_wear_indicator\datasets\train\images"
ANN_DIR = r"C:\Users\romai\tire_wear_indicator\datasets\train\annotations"

bad = []

for img in os.listdir(IMG_DIR):
    if not img.lower().endswith((".jpg",".jpeg",".png")):
        continue

    name = os.path.splitext(img)[0]
    xml_path = os.path.join(ANN_DIR, name + ".xml")

    if not os.path.exists(xml_path):
        bad.append((img, "pas de XML"))
        continue

    try:
        root = ET.parse(xml_path).getroot()
        objects = root.findall("object")

        if len(objects) == 0:
            bad.append((img, "aucune box"))
    except Exception as e:
        bad.append((img, f"XML corrompu: {e}"))

print("=== Images suspectes ===")
for b in bad:
    print(b)

print(f"\nTotal : {len(bad)} images à problème")
