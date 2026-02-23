import torch
from torchvision import transforms, models
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_ATTRS = 4

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, NUM_ATTRS)
model.load_state_dict(torch.load("model.pth", map_location=DEVICE))
model = model.to(DEVICE)
model.eval()


def predict(image_path, threshold=0.5):

    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img)
        probs = torch.sigmoid(outputs)[0]

    attrs_present = [i for i, p in enumerate(probs) if p > threshold]

    print("Attributes present:", attrs_present)


# Example
predict("images/image_245.jpg")