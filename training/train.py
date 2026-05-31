# Point d'entrée standalone pour l'entraînement FasterRCNN (TemoinVOCDataset)
# La logique de boucle est dans train_eval.py

import torch
from torch.utils.data import DataLoader

from datasets.dataset import TemoinVOCDataset, CLASS_NAMES
from models.model import get_fasterrcnn_resnet50_fpn
from training.train_eval import train_and_evaluate, detection_collate


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = TemoinVOCDataset("datasets/train/images", "datasets/train/annotations")
    val_dataset   = TemoinVOCDataset("datasets/val/images",   "datasets/val/annotations")

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True,
                              num_workers=0, collate_fn=detection_collate)
    val_loader   = DataLoader(val_dataset,   batch_size=4, shuffle=False,
                              num_workers=0, collate_fn=detection_collate)

    num_classes = 1 + len(CLASS_NAMES)
    model = get_fasterrcnn_resnet50_fpn(num_classes=num_classes, freeze_backbone=True)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    train_and_evaluate(
        model, train_loader, val_loader,
        optimizer, scheduler, device,
        epochs=20,
        output_dir="outputs_temoin",
        prefix="fasterrcnn_temoin",
    )


if __name__ == "__main__":
    main()
