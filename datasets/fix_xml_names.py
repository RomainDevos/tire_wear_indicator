import os
import xml.etree.ElementTree as ET

ROOT = r"C:\Users\romai\tire_wear_indicator\datasets"

REPLACEMENTS = {
    "temoin:0": "temoin_0",
    "temoin:25": "temoin_25",
    "temoin:50": "temoin_50",
    "temoin:75": "temoin_75",
    "temoin:80": "temoin_80",
    "temoin:90": "temoin_90",
}

def fix_xml(path):
    tree = ET.parse(path)
    root = tree.getroot()

    changed = False

    for obj in root.findall("object"):
        name_tag = obj.find("name")
        if name_tag is not None:
            old = name_tag.text.strip()
            if old in REPLACEMENTS:
                name_tag.text = REPLACEMENTS[old]
                changed = True

    if changed:
        tree.write(path)
        print(f"✔ FIXED {path}")

def scan_folder(folder):
    for fname in os.listdir(folder):
        if fname.lower().endswith(".xml"):
            fix_xml(os.path.join(folder, fname))

if __name__ == "__main__":
    for subset in ["train/annotations", "val/annotations"]:
        print(f"\n--- SCAN {subset} ---")
        scan_folder(os.path.join(ROOT, subset))
