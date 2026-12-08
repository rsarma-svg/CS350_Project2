
import torch
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay
from dataset import get_dataloaders
from model import load_model
from train import get_device
from pathlib import Path

def evaluate(y_true, y_pred, countries, model_name):
    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(range(len(countries))),
        average="macro",
        zero_division=0
    )

    print(f"\nModel: {model_name}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")


    fig, ax = plt.subplots(figsize=(16, 16))

    display = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        colorbar=False,
        labels=list(range(len(countries))),
        display_labels=countries,
        xticks_rotation=90,
        include_values=False,
        cmap="Blues",
        ax=ax
    )
    
    cm = display.confusion_matrix
    country_accuracy = cm.diagonal() / cm.sum(axis=1)
    ranked = sorted(zip(country_accuracy, countries))
    print("3 hardest countries:")
    for acc, country in ranked[:3]:
        print(f"{country}: {acc:.4f}")
    print("3 easiest countries:")
    for acc, country in ranked[-3:]:
        print(f"{country}: {acc:.4f}")
    
    fig.colorbar(display.im_, ax=ax, shrink=0.74, pad=0.02)
    ax.tick_params(labelsize=8)
    plt.title(model_name)
    plt.tight_layout()
    figures_dir = Path("figures")
    figures_dir.mkdir(exist_ok=True)
    fig.savefig(figures_dir / f"{model_name}_confusion_matrix.png", dpi=200)
    plt.close()


def majority_baseline(train_loader, test_loader, countries):
    train_labels = train_loader.dataset.targets
    test_labels = test_loader.dataset.targets
    majority_country = Counter(train_labels).most_common(1)[0][0]
    predictions = [majority_country] * len(test_labels)

    print(f"Most frequent country: {countries[majority_country]}")
    evaluate(test_labels, predictions, countries, "majority_baseline")


def evaluate_model(model, test_loader, countries, device, model_name):
    model.to(device)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            y_true.extend(labels.tolist())
            y_pred.extend(predictions.cpu().tolist())

    evaluate(y_true, y_pred, countries, model_name)


if __name__ == "__main__":
    train_loader, val_loader, test_loader, countries = get_dataloaders()
    device = get_device()
    majority_baseline(train_loader, test_loader, countries)
    
    if not Path("checkpoints").exists():
        print("No checkpoints found. Please train the model first.")
        exit(1)
    
    for checkpoint in sorted(Path("checkpoints").glob("*.pt")):
        
        model, model_countries, info = load_model(checkpoint, device)
        
        evaluate_model(model, test_loader, model_countries, device, checkpoint.stem)
