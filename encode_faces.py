import os, cv2, pickle
import numpy as np
from facenet_pytorch import InceptionResnetV1, MTCNN

mtcnn = MTCNN()
model = InceptionResnetV1(pretrained='vggface2').eval()

data = []
labels = []

dataset_path = "dataset"

for person in os.listdir(dataset_path):
    for img_name in os.listdir(f"{dataset_path}/{person}"):
        img = cv2.imread(f"{dataset_path}/{person}/{img_name}")
        face = mtcnn(img)
        if face is not None:
            emb = model(face.unsqueeze(0))
            data.append(emb.detach().numpy()[0])
            labels.append(person)

with open("embeddings/face_embeddings.pkl", "wb") as f:
    pickle.dump((data, labels), f)

print("✔ Face Encodings Generated Successfully")
