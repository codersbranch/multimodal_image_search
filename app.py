import pickle
import faiss
import torch
import open_clip
import numpy as np
from PIL import Image
import streamlit as st
import pathlib
from pathlib import Path


def build_index(folder_path):

    folder = pathlib.Path(folder_path)

    if not folder.exists():
        raise Exception(
            f"Folder not found: {folder_path}"
        )

    embeddings = []
    image_paths = []

    valid_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    }

    files = [
        f for f in folder.rglob("*")
        if f.suffix.lower() in valid_extensions
    ]

    if len(files) == 0:
        raise Exception(
            "No images found"
        )

    progress = st.progress(0)

    for idx, file in enumerate(files):

        try:

            image = preprocess(
                Image.open(file).convert("RGB")
            ).unsqueeze(0).to(device)

            with torch.no_grad():

                embedding = model.encode_image(
                    image
                )

                embedding /= embedding.norm(
                    dim=-1,
                    keepdim=True
                )

            embeddings.append(
                embedding.cpu().numpy()[0]
            )

            image_paths.append(
                str(file)
            )

        except Exception as e:

            st.warning(
                f"Skipped: {file}"
            )

        progress.progress(
            (idx + 1) / len(files)
        )

    embeddings = np.array(
        embeddings,
        dtype=np.float32
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(
        embeddings
    )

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

    return len(image_paths)


# -----------------------
# Load Model
# -----------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k"
)

model = model.to(device)

tokenizer = open_clip.get_tokenizer(
    "ViT-B-32"
)

# -----------------------
# Load FAISS
# -----------------------

index = None
image_paths = []

if Path("faiss_index.bin").exists() and Path("image_paths.pkl").exists():

    index = faiss.read_index(
        "faiss_index.bin"
    )

    with open(
        "image_paths.pkl",
        "rb"
    ) as f:

        image_paths = pickle.load(f)
# -----------------------
# Text Search
# -----------------------

def search_by_text(
    query,
    top_k=5,
    threshold=0.2
):

    text = tokenizer([query]).to(device)
    with torch.no_grad():
        embedding = model.encode_text(text)
        embedding /= embedding.norm(
            dim=-1,
            keepdim=True
        )

    embedding = embedding.cpu().numpy().astype(
        np.float32
    )

    scores, ids = index.search(
        embedding,
        top_k
    )

    results = []
    for score, idx in zip(scores[0], ids[0]):    
        if score >= threshold:
            image_path = image_paths[idx]
            results.append(
                {
                    "filename": Path(image_path).name,
                    "path": image_path,
                    "score": float(score)
                }
            )

    return results

# -----------------------
# Image Search
# -----------------------
def search_by_image(
    image,
    top_k=3,
    threshold=0.7
):

    image = preprocess(
        image.convert("RGB")
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model.encode_image(
            image
        )

        embedding /= embedding.norm(
            dim=-1,
            keepdim=True
        )

    embedding = embedding.cpu().numpy().astype(
        np.float32
    )

    scores, ids = index.search(
        embedding,
        top_k
    )

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if score >= threshold:
            image_path = image_paths[idx]
            results.append(
                {
                    "filename": Path(image_path).name,
                    "path": image_path,
                    "score": float(score)
                }
            )

    return results
# -----------------------
# UI
# -----------------------

st.title(
    "Multimodal Image Search"
)

tab1, tab2, tab3 = st.tabs(
    [
        "Build Index",
        "Text Search",
        "Image Search"
    ]
)
# -----------------------
# TEXT SEARCH
# -----------------------

with tab1:

    st.subheader(
        "Create Vector Index"
    )

    folder_path = st.text_input(
        "Folder Path"
    )

    if st.button(
        "Build Index"
    ):

        try:

            count = build_index(
                folder_path
            )

            st.success(
                f"Indexed {count} images"
            )

        except Exception as e:

            st.error(str(e))

with tab2:

    query = st.text_input(
        "Search images"
    )

    if st.button(
        "Search by Text"
    ):

        results = search_by_text(query)
      

        cols = st.columns(3)

        for i, item in enumerate(results):

            with cols[i % 3]:

                st.image(
                    item["path"],
                   
                )

                st.caption(
                    item["filename"]
                )

                st.caption(
                    f"Score: {item['score']:.3f}"
                )
                st.code(
                        item["path"]
                    )

# -----------------------
# IMAGE SEARCH
# -----------------------

with tab3:

    uploaded_file = st.file_uploader(
        "Upload image",
        type=[
            "jpg",
            "jpeg",
            "png"
        ]
    )

    if uploaded_file:

        image = Image.open(
            uploaded_file
        )

        st.image(
            image,
            caption="Query Image",
            width=300
        )

        if st.button(
            "Find Similar Images"
        ):

            results = search_by_image(image)

            cols = st.columns(3)

            for i, item in enumerate(results):

                with cols[i % 3]:

                    st.image(
                        item["path"],
                        width=250
                    )

                    st.caption(
                        f"📄 {item['filename']}"
                    )

                    st.caption(
                        f"🎯 Score: {item['score']:.3f}"
                    )

                    st.code(
                        item["path"]
                    )