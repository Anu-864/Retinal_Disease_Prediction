import torch
import torch.nn as nn
import torch.optim as optim
import config
from dataset import trainloader, valloader
from model import CNN

model = CNN().to(config.device)
criterion = nn.CrossEntropyLoss(weight=config.class_weights)
optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

best_acc = 0.0
train_losses = []
val_losses = []
val_accuracies = []

for epoch in range(config.epochs):
    model.train()
    epoch_training_loss = 0.0

    for image, label in trainloader:
        image, label = image.to(config.device), label.to(config.device)
        label = label.squeeze().long()

        optimizer.zero_grad()
        output = model(image)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()
        epoch_training_loss += loss.item()

    avg_train_loss = epoch_training_loss / len(trainloader)
    train_losses.append(avg_train_loss)

    model.eval()
    epoch_val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for image, label in valloader:
            image, label = image.to(config.device), label.to(config.device)
            label = label.squeeze().long()

            output = model(image)
            loss = criterion(output, label)
            epoch_val_loss += loss.item()

            _, predicted = torch.max(output, 1)
            correct += (predicted == label).sum().item()
            total += label.size(0)

    avg_val_loss = epoch_val_loss / len(valloader)
    val_acc = correct / total * 100
    val_losses.append(avg_val_loss)
    val_accuracies.append(val_acc)

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "best_model.pth")
        print(f"Best model saved with accuracy:{best_acc}")

    print(f"epoch {epoch+1} | train_loss = {avg_train_loss:.4f} | val_loss = {avg_val_loss:.4f} | val_acc = {val_acc:.2f}%")