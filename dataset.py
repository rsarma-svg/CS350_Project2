from torchvision import datasets, transforms
from torch.utils.data import DataLoader

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_preprocess = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.25,1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

val_test_preprocess = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

def get_dataloaders(batch_size=32, num_workers=4):
    train_set = datasets.ImageFolder("data/train", transform=train_preprocess)
    val_set = datasets.ImageFolder("data/val", transform=val_test_preprocess)
    test_set = datasets.ImageFolder("data/test", transform=val_test_preprocess)

    assert train_set.classes == val_set.classes == test_set.classes

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers, persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_set, batch_size=batch_size, num_workers=num_workers, persistent_workers=num_workers > 0)
    test_loader = DataLoader(test_set, batch_size=batch_size, num_workers=num_workers, persistent_workers=num_workers > 0)

    return train_loader, val_loader, test_loader, train_set.classes

if __name__ == "__main__":

    train_loader, val_loader, test_loader, classes = get_dataloaders()

    print(len(classes), "countries")
    print(len(train_loader), len(val_loader), len(test_loader), "batches")

    images, labels = next(iter(train_loader))
    print(images.shape, images.dtype)