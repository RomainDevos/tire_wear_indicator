import os
import xml.etree.ElementTree as ET
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

CLASS_NAMES = [
    "temoin_0",
    "temoin_25",
    "temoin_50",
    "temoin_75",
    "temoin_80",
    "temoin_90"
]


class TemoinVOCDataset(Dataset):
    def __init__(self, img_dir, ann_dir, transforms=None):
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.transforms = transforms

        self.images = [
            f for f in os.listdir(img_dir)
            if f.lower().endswith((".jpg", ".png", ".jpeg"))
        ]

        print(f"[TemoinVOCDataset] Chargé : {len(self.images)} images")

        self.to_tensor = T.ToTensor()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        filename = self.images[idx]
        img_path = os.path.join(self.img_dir, filename)
        xml_path = os.path.join(self.ann_dir, os.path.splitext(filename)[0] + ".xml")

        image = Image.open(img_path).convert("RGB")
        
        # 🔥 conversion PIL → Tensor
        image = self.to_tensor(image)

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        if os.path.isfile(xml_path):
            root = ET.parse(xml_path).getroot()

            for obj in root.findall("object"):
                # 1) nom brut dans le XML (temoin:0, temoin:95, etc.)
                raw_cls = obj.find("name").text.strip()

                # 2) normalisation : ":" → "_"
                cls = raw_cls.replace(":", "_")

                # 3) regroupement éventuel de 95 avec 90
                if cls == "temoin_95":
                    cls = "temoin_90"

                # 4) on ignore ce qui ne fait pas partie de nos classes
                if cls not in CLASS_NAMES:
                    continue

                cls_id = CLASS_NAMES.index(cls) + 1

                bbox = obj.find("bndbox")
                xmin = float(bbox.find("xmin").text)
                ymin = float(bbox.find("ymin").text)
                xmax = float(bbox.find("xmax").text)
                ymax = float(bbox.find("ymax").text)

                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(cls_id)
                areas.append((xmax - xmin) * (ymax - ymin))
                iscrowd.append(0)


        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)
        areas = torch.tensor(areas, dtype=torch.float32)
        iscrowd = torch.tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "area": areas,
            "iscrowd": iscrowd,
            "image_id": torch.tensor([idx])
        }

        return image, target
