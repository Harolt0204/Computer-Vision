import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

classes = ["background","harolt"]

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

model = models.resnet18(pretrained=False)

model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features,2)
)

model.load_state_dict(torch.load("model.pth",map_location="cpu"))

model.eval()

st.title("Student Face Classifier")

uploaded_file = st.file_uploader("Upload image")

if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(image)

    img = transform(image).unsqueeze(0)

    with torch.no_grad():

        outputs = model(img)

        probabilities = torch.nn.functional.softmax(outputs[0],dim=0)

        _,pred = torch.max(outputs,1)

    label = classes[pred.item()]

    st.subheader("Prediction")
    st.write(label)

    st.write("Confidence")
    st.write(f"Background: {probabilities[0]:.2f}")
    st.write(f"Harolt: {probabilities[1]:.2f}")