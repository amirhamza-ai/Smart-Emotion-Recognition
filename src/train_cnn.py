import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm
from .config import TRAIN_DIR, TEST_DIR, MODEL_DIR, OUTPUT_DIR, CLASSES
from .data import collect_samples, FERImageDataset
from .preprocessing.pipeline import PREPROCESS_MODES
from .model import EmotionCNN

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)
    total_loss, all_y, all_pred = 0.0, [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for x, y in tqdm(loader, leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            total_loss += loss.item() * y.size(0)
            all_y.extend(y.detach().cpu().numpy())
            all_pred.extend(logits.argmax(1).detach().cpu().numpy())
    return total_loss / len(loader.dataset), accuracy_score(all_y, all_pred), f1_score(all_y, all_pred, average="macro")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=9)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--preprocess", choices=PREPROCESS_MODES, default="baseline")
    parser.add_argument("--final-test", action="store_true", help="Run the held-out test evaluation only after model selection is complete")
    args = parser.parse_args()

    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    all_train = collect_samples(TRAIN_DIR)
    train_samples, val_samples = train_test_split(
        all_train, test_size=0.12, random_state=42,
        stratify=[label for _, label in all_train]
    )
    # Test is never used in fitting or validation-based checkpoint selection.
    test_samples = collect_samples(TEST_DIR) if args.final_test else []

    train_ds = FERImageDataset(train_samples, train=True, preprocess_mode=args.preprocess)
    val_ds = FERImageDataset(val_samples, train=False, preprocess_mode=args.preprocess)
    test_ds = FERImageDataset(test_samples, train=False, preprocess_mode=args.preprocess) if args.final_test else None

    workers = args.workers if device.type == "cuda" else 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=workers, pin_memory=device.type == "cuda",
                              persistent_workers=workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=workers, pin_memory=device.type == "cuda") if args.final_test else None

    counts = np.bincount([label for _, label in train_samples], minlength=len(CLASSES))
    class_weights = len(train_samples) / (len(CLASSES) * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.04
    )
    model = EmotionCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_f1, stale = -1.0, 0
    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_f1 = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion, optimizer, device, False)
        scheduler.step(val_f1)
        row = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
               "train_macro_f1": train_f1, "val_loss": val_loss,
               "val_accuracy": val_acc, "val_macro_f1": val_f1}
        history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs} | train acc {train_acc:.4f} | "
              f"val acc {val_acc:.4f} | val macro-F1 {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, stale = val_f1, 0
            checkpoint_payload = {
                "model_state": model.state_dict(),
                "classes": CLASSES,
                "best_val_macro_f1": best_f1,
                "best_val_accuracy": val_acc,
                "epoch": epoch,
                "architecture": "EmotionCNN-48x48-v1",
                "preprocess_mode": args.preprocess
            }
            torch.save(checkpoint_payload, MODEL_DIR / f"emotion_cnn_{args.preprocess}.pth")
            torch.save(checkpoint_payload, MODEL_DIR / "emotion_cnn.pth")
        else:
            stale += 1
            if stale >= args.patience:
                print("Early stopping triggered.")
                break

    (OUTPUT_DIR / f"training_history_{args.preprocess}.json").write_text(json.dumps(history, indent=2))
    checkpoint = torch.load(MODEL_DIR / f"emotion_cnn_{args.preprocess}.pth", map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    results = {
        "model": "CNN",
        "preprocess_mode": args.preprocess,
        "best_epoch": checkpoint["epoch"],
        "best_validation_macro_f1": best_f1,
        "validation_accuracy_at_best_f1": checkpoint.get("best_val_accuracy"),
        "train_images": len(train_samples),
        "validation_images": len(val_samples),
        "device": str(device),
        "training_seconds": round(time.time() - start, 2)
    }
    if args.final_test:
        test_loss, test_acc, test_f1 = run_epoch(model, test_loader, criterion, optimizer, device, False)
        results.update({"test_loss": test_loss, "test_accuracy": test_acc,
                        "test_macro_f1": test_f1, "test_images": len(test_samples)})
    (OUTPUT_DIR / f"cnn_results_{args.preprocess}.json").write_text(json.dumps(results, indent=2))
    (OUTPUT_DIR / "cnn_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print("Saved model:", MODEL_DIR / "emotion_cnn.pth")

if __name__ == "__main__":
    main()
