# CS360_Project2: Fine-Tuning ResNet to Identify Countries from StreetView Data

Requirements: Python 3.12 or newer

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```



## Reproducing the Experiment
First prepare the data, then split into training, validation and test sets:

1. Run prepare_data.py once
2. Run split.py once
3. Run train.py to train all three ResNets (18, 34, 50), each as a frozen-feature baseline and fully fine-tuned

```bash
python train.py                                   # all 6 runs
python train.py --models resnet50 --modes finetuned --epochs 15   # just one
```

Each run saves its best model (by validation accuracy) to `checkpoints/<model>_<mode>.pt`,
e.g. `checkpoints/resnet50_finetuned.pt`, and appends a row to `checkpoints/training_results.csv`
(validation accuracy, training time, images/sec, device). The checkpoint also stores the country list,
hardware, timing and per-epoch history. Load one with:

```python
from model import load_model
model, countries, info = load_model("checkpoints/resnet50_finetuned.pt", device)
```

Run `python predict.py` to classify a single image with a trained model. Pass the image path with `--image` and a checkpoint saved by `train.py` with `--checkpoint`. Both arguments are required.

```bash
python predict.py --image path/to/image.jpg --checkpoint checkpoints/resnet50_finetuned.pt
```

Run `python evaluate.py` to save the majority baseline and model confusion matrices to `figures/`.




References:
1. HuggingFace Documentation
- Data Streaming: https://huggingface.co/docs/datasets/stream

2. PyTorch Documentation
- Data Loader: https://docs.pytorch.org/docs/2.15/data.html#torch.utils.data.DataLoader
- Fixed Seed for Reproducibility: https://docs.pytorch.org/docs/main/notes/randomness.html
- ResNet: https://pytorch.org/hub/pytorch_vision_resnet/
- Transforms: https://docs.pytorch.org/vision/main/transforms.html

3. GeeksforGeeks
- Python PIL .convert(): https://www.geeksforgeeks.org/python/python-pil-image-convert-method/
- Python PIL .resize(): https://www.geeksforgeeks.org/python/python-pil-image-resize-method/
- Python PIL .save(): https://www.geeksforgeeks.org/python/python-pil-image-save-method/
- Python List Files: https://www.geeksforgeeks.org/python/python-list-all-files-in-directory-and-subdirectories/
- Python Moving Files: https://www.geeksforgeeks.org/python/how-to-move-files-and-directories-in-python/

4. Scikit-learn Documentation
- Accuracy Score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html
- F1 Score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
- Confusion Matrix Display: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html