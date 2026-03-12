import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transformaciones
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ToTensor()
])

# Dataset
dataset = datasets.ImageFolder("dataset", transform=transform)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(dataset,[train_size,val_size])

# Hiperparametros a probar
learning_rates = [0.001, 0.0001]
batch_sizes = [8,16]
optimizers = ["adam","sgd"]

best_accuracy = 0
best_params = {}

for lr in learning_rates:
    for batch in batch_sizes:
        for opt in optimizers:

            train_loader = DataLoader(train_dataset,batch_size=batch,shuffle=True)
            val_loader = DataLoader(val_dataset,batch_size=batch)

            model = models.resnet18(pretrained=True)

            for param in model.parameters():
                param.requires_grad = False

            model.fc = nn.Linear(model.fc.in_features,2)

            model = model.to(device)

            criterion = nn.CrossEntropyLoss()

            if opt == "adam":
                optimizer = optim.Adam(model.fc.parameters(),lr=lr)
            else:
                optimizer = optim.SGD(model.fc.parameters(),lr=lr)

            # entrenamiento corto
            for epoch in range(3):

                for images,labels in train_loader:

                    images,labels = images.to(device),labels.to(device)

                    optimizer.zero_grad()

                    outputs = model(images)

                    loss = criterion(outputs,labels)

                    loss.backward()

                    optimizer.step()

            # validacion
            correct = 0
            total = 0

            with torch.no_grad():

                for images,labels in val_loader:

                    images,labels = images.to(device),labels.to(device)

                    outputs = model(images)

                    _,pred = torch.max(outputs,1)

                    total += labels.size(0)
                    correct += (pred == labels).sum().item()

            accuracy = correct / total

            print(f"LR:{lr} Batch:{batch} Opt:{opt} Acc:{accuracy}")

            if accuracy > best_accuracy:

                best_accuracy = accuracy
                best_params = {
                    "learning_rate":lr,
                    "batch_size":batch,
                    "optimizer":opt
                }

print("\nBest Parameters:")
print(best_params)

print("Best Accuracy:",best_accuracy)