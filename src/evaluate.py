import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import config
from dataset import testloader, class_names
from model import CNN

model = CNN().to(config.device)
model.load_state_dict(torch.load("best_model.pth"))

correct_label = 0.0
total_label = 0.0

model.eval()

with torch.no_grad():
    for image, label in testloader:
        image, label = image.to(config.device), label.to(config.device)
        label = label.squeeze().long()
        output = model(image)
        _, predicted = torch.max(output, 1)

        correct_label += (predicted == label).sum().item()
        total_label += label.size(0)

print(f"accuracy = {(correct_label/total_label)*100}")

all_preds = []
all_labels = []

with torch.no_grad():
    for image, label in testloader:
        image, label = image.to(config.device), label.to(config.device)
        label = label.squeeze().long()
        output = model(image)
        _, predicted = torch.max(output, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(label.cpu().numpy())

labels_list = list(class_names.values())

print(classification_report(all_labels, all_preds, target_names=labels_list))
print(confusion_matrix(all_labels, all_preds))

disp = ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrix(all_labels, all_preds),
    display_labels=labels_list
)

disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.show()