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