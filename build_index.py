import os
import pickle
import faiss
import torch
import open_clip
import numpy as np

from PIL import Image

IMAGE_FOLDER = "images"

device = "cuda" if torch.cuda.is_available() else "cpu"

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k"
)

model = model.to(device)

embeddings = []
image_paths = []

for file in os.listdir(IMAGE_FOLDER):

    if file.lower().endswith((".jpg", ".jpeg", ".png")):

        path = os.path.join(IMAGE_FOLDER, file)

        image = preprocess(
            Image.open(path).convert("RGB")
        ).unsqueeze(0).to(device)

        with torch.no_grad():

            embedding = model.encode_image(image)

            embedding /= embedding.norm(
                dim=-1,
                keepdim=True
            )

        embeddings.append(
            embedding.cpu().numpy()[0]
        )

        image_paths.append(path)

embeddings = np.array(
    embeddings,
    dtype=np.float32
)

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)

faiss.write_index(
    index,
    "faiss_index.bin"
)

with open(
    "image_paths.pkl",
    "wb"
) as f:

    pickle.dump(
        image_paths,
        f
    )

print("Index created")