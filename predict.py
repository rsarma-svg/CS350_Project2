import torch
import argparse
from PIL import Image
from dataset import val_test_preprocess
from model import load_model
from train import get_device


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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # add argument for image and checkpoint path
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    device = get_device()

    model, countries, info = load_model(args.checkpoint, device)

    country = predict(model, args.image, countries, device)

    print(f"Predicted country: {country}")