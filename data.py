from datasets import load_dataset
from PIL import Image
from pathlib import Path

dataset = load_dataset("deboradum/GeoGuessr-countries", split="train", streaming=True)
