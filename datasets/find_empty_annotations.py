import os
import xml.etree.ElementTree as ET

ANN_DIR = r"C:\Users\romai\tire_wear_indicator\datasets\train\annotations"

empty = []

for xml_file in os.listdir(ANN_DIR):
    if not xml_file.endswith(".xml"):
        continue

    xml_path = os.path.join(ANN_DIR, xml_file)

    try:
        root = ET.parse(xml_path).getroot()
    except:
        print("❌ XML illisible:", xml_file)
        continue

    objects = root.findall("object")

    if len(objects) == 0:
        empty.append(xml_file)

print("\n=== Résultat ===")
print("XML sans aucune box :", len(empty))
for e in empty:
    print(" -", e)
