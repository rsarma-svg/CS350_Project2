from datasets import load_dataset
from PIL import Image
from pathlib import Path


for split, folder_name in [("train", "train_val"), ("test", "test")]:
    dataset = load_dataset("deboradum/GeoGuessr-countries", split=split, streaming=True)
    names = dataset.features["label"].names

    for i, example in enumerate(dataset):
        country = names[example["label"]]

        folder = Path("data") / folder_name / country
        folder.mkdir(parents=True, exist_ok=True)

        path = folder / f"{i:05d}.jpg"
        if path.exists():
            continue

        image = example["image"].convert("RGB").resize((1280,720), Image.LANCZOS)
        image.save(path, quality=90)

        if i % 500 == 0:
            print(split, i, country)