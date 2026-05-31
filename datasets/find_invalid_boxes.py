import os
import xml.etree.ElementTree as ET
from PIL import Image

IMG_DIR = r"C:\Users\romai\tire_wear_indicator\datasets\train\images"
ANN_DIR = r"C:\Users\romai\tire_wear_indicator\datasets\train\annotations"

invalid = []

for xml_file in os.listdir(ANN_DIR):
    if not xml_file.endswith(".xml"):
        continue

    xml_path = os.path.join(ANN_DIR, xml_file)
    img_name = xml_file.replace(".xml", ".jpg")
    img_path = os.path.join(IMG_DIR, img_name)

    if not os.path.exists(img_path):
        continue

    img = Image.open(img_path)
    W, H = img.size

    try:
        root = ET.parse(xml_path).getroot()
    except:
        print("❌ XML illisible:", xml_file)
        continue

    for obj in root.findall("object"):
        bbox = obj.find("bndbox")
        xmin = float(bbox.find("xmin").text)
        ymin = float(bbox.find("ymin").text)
        xmax = float(bbox.find("xmax").text)
        ymax = float(bbox.find("ymax").text)

        # Conditions invalides
        if (
            xmin < 0 or ymin < 0 or
            xmax > W or ymax > H or
            xmax <= xmin or ymax <= ymin
        ):
            invalid.append((xml_file, (xmin, ymin, xmax, ymax), (W, H)))
            break  # pas besoin de lire plus d'objets

print("\n=== Résultat ===")
print("XML avec boîtes INVALIDES :", len(invalid))
for f, box, shape in invalid[:20]:
    print(f" - {f} box={box} image={shape}")

if len(invalid) > 20:
    print(f"... {len(invalid)-20} autres")
