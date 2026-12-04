import random
from pathlib import Path
import shutil

random.seed(0)

for country_folder in sorted(Path("data/train_val").iterdir()):
    if not country_folder.is_dir():
        continue
    
    images = sorted(country_folder.glob("*.jpg"))
    random.shuffle(images)
    val_images = images[:40]

    val_folder = Path("data/val") / country_folder.name
    val_folder.mkdir(parents=True, exist_ok=True)

    for image in val_images:
        shutil.move(image, val_folder/image.name)

    print(country_folder.name, len(val_images))

Path("data/train_val").rename("data/train")