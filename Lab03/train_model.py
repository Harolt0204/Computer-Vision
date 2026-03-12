import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data Augmentation
train_transform = transforms.Compose([
    
    transforms.Resize((224,224)),
    
    transforms.RandomHorizontalFlip(p=0.5),
    
    transforms.RandomRotation(25),
    
    transforms.RandomResizedCrop(224, scale=(0.8,1.0)),
    
    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.3
    ),
    
    transforms.ToTensor()
])

val_transform = transforms.Compose([
    
    transforms.Resize((224,224)),
    
    transforms.ToTensor()
])

# Dataset
dataset = datasets.ImageFolder("dataset", transform=train_transform)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(dataset, [train_size,val_size])

train_loader = DataLoader(train_dataset,batch_size=16,shuffle=True)
val_loader = DataLoader(val_dataset,batch_size=16)

# Transfer Learning
model = models.resnet18(pretrained=True)

# congelar todas las capas
for param in model.parameters():
    param.requires_grad = False

# descongelar layer4 (mejora generalización)
for param in model.layer4.parameters():
    param.requires_grad = True

# nueva capa final con dropout
model.fc = nn.Sequential(
    
    nn.Dropout(0.5),
    
    nn.Linear(model.fc.in_features,2)
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(), lr=0.0001)

epochs = 12

for epoch in range(epochs):

    model.train()
    
    running_loss = 0

    for images,labels in train_loader:

        images,labels = images.to(device),labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs,labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    # validation
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images,labels in val_loader:

            images,labels = images.to(device),labels.to(device)

            outputs = model(images)

            _,pred = torch.max(outputs,1)

            total += labels.size(0)

            correct += (pred == labels).sum().item()

    acc = correct/total

    print(f"Epoch {epoch+1}/{epochs} Loss:{running_loss:.3f} Val Accuracy:{acc:.3f}")

torch.save(model.state_dict(),"model.pth")

print("Modelo guardado")