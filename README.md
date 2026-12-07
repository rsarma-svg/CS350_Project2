CS360_Project2: Fine-Tuning ResNet to Identify Countries from StreetView Data

Requirements: Python 3.12 or newer

bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
Reproducing the Experiment

First prepare the data, then split into training, validation and test sets:

Run prepare_data.py once
Run split.py once
Run train.py to train all three ResNets (18, 34, 50), each as a frozen-feature baseline and fully fine-tuned
bash
python train.py                                   # all 6 runs
python train.py --models resnet50 --modes finetuned --epochs 15   # just one

Each run saves its best model (by validation accuracy) to checkpoints/<model>_<mode>.pt, e.g. checkpoints/resnet50_finetuned.pt, and appends a row to checkpoints/training_results.csv (validation accuracy, training time, images/sec, device). The checkpoint also stores the country list, hardware, timing and per-epoch history. Load one with:

python
from model import load_model
model, countries, info = load_model("checkpoints/resnet50_finetuned.pt", device)

References:

HuggingFace Documentation
Data Streaming: https://huggingface.co/docs/datasets/stream
PyTorch Documentation
Data Loader: https://docs.pytorch.org/docs/2.15/data.html#torch.utils.data.DataLoader
Fixed Seed for Reproducibility: https://docs.pytorch.org/docs/main/notes/randomness.html
ResNet: https://pytorch.org/hub/pytorch_vision_resnet/
Transforms: https://docs.pytorch.org/vision/main/transforms.html
GeeksforGeeks
Python PIL .convert(): https://www.geeksforgeeks.org/python/python-pil-image-convert-method/
Python PIL .resize(): https://www.geeksforgeeks.org/python/python-pil-image-resize-method/
Python PIL .save(): https://www.geeksforgeeks.org/python/python-pil-image-save-method/
Python List Files: https://www.geeksforgeeks.org/python/python-list-all-files-in-directory-and-subdirectories/
Python Moving Files: https://www.geeksforgeeks.org/python/how-to-move-files-and-directories-in-python/