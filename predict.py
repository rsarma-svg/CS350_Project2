import torch
import argparse
from PIL import Image
from dataset import val_test_preprocess


def predict(model, image_path, countries, device):
    model.to(device)
    model.eval()

    image = Image.open(image_path).convert("RGB")

    image = val_test_preprocess(image)
    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        prediction = output.argmax(dim=1).item()

    return countries[prediction]

# need to add main to load the model and call predict function here after model training with frozen feature classifier or fine-tuned resnet