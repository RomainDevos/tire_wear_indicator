import os

IMG_DIR = r"C:\Users\romai\tire_wear_indicator\datasets\train\images"
ANN_DIR = r"C:\Users\romai\tire_wear_indicator\datasets\train\annotations"

bad = []

for img in os.listdir(IMG_DIR):
    if not img.lower().endswith(".jpg"):
        continue
    xml = img.replace(".jpg", ".xml")
    if not os.path.exists(os.path.join(ANN_DIR, xml)):
        bad.append(img)

print("Images sans XML :", len(bad))
for b in bad:
    print(" -", b)
