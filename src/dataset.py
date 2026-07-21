from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from medmnist import OCTMNIST

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_set = OCTMNIST(split="train", download=True, transform=train_transform)
test_set = OCTMNIST(split="test", download=True, transform=test_transform)
val_set = OCTMNIST(split="val", download=True, transform=test_transform)

trainloader = DataLoader(train_set, batch_size=64, shuffle=True)
testloader = DataLoader(test_set, batch_size=64)
valloader = DataLoader(val_set, batch_size=64)

class_names = train_set.info['label']