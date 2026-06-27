# Multimodal Image Search with OpenCLIP, FAISS, and Streamlit

A multimodal image search application that enables users to search images using either natural language text queries or an example image. The application uses OpenCLIP to generate embeddings and FAISS for fast similarity search.

## Features

* Build a vector index from local image folders
* Search images using natural language descriptions
* Find visually similar images using image-to-image search
* Fast vector similarity search with FAISS
* Interactive Streamlit web interface
* Display similarity scores and image locations
* Supports JPG, JPEG, PNG, BMP, and WEBP images

## How It Works

### Indexing

1. Scan a folder for images.
2. Generate image embeddings using OpenCLIP.
3. Normalize embeddings.
4. Store embeddings in a FAISS index.
5. Save image paths for retrieval.

### Text Search

1. Convert the user's text query into an embedding.
2. Compare the text embedding against indexed image embeddings.
3. Return the most relevant images and similarity scores.

### Image Search

1. Upload an image.
2. Generate an embedding for the uploaded image.
3. Compare it against indexed image embeddings.
4. Return visually similar images.

## Project Structure

```text
multimodal_image_search/
│
├── app.py
├── faiss_index.bin
├── image_paths.pkl
├── requirements.txt
└── README.md
```

## Installation

### Clone the Repository

```bash
git clone https://github.com/codersbranch/multimodal_image_search.git
cd multimodal-image-search
```

### Create a Virtual Environment

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install streamlit torch open-clip-torch faiss-cpu pillow numpy
```

## Running the Application

```bash
streamlit run app.py
```

## Usage

### Step 1: Build the Index

1. Open the application.
2. Navigate to the **Build Index** tab.
3. Enter the folder path containing images.
4. Click **Build Index**.

The application will create:

* `faiss_index.bin`
* `image_paths.pkl`

### Step 2: Search Using Text

Example queries:

* passport size photo
* person wearing blue hoodie
* sunset at beach
* dog running on grass
* mountain landscape

The application returns the most relevant images with similarity scores.

### Step 3: Search Using an Image

1. Open the **Image Search** tab.
2. Upload an image.
3. Click **Find Similar Images**.
4. View the most visually similar images.

## Supported Image Formats

* JPG
* JPEG
* PNG
* BMP
* WEBP

## Technologies Used

* OpenCLIP
* FAISS
* PyTorch
* Streamlit
* Pillow
* NumPy

## Hardware Requirements

### Minimum

* Dual-core CPU
* 4 GB RAM
* 2 GB free storage

### Recommended

* Intel i5 / Ryzen 5 or higher
* 8 GB+ RAM
* SSD storage
* NVIDIA GPU (optional but recommended for faster indexing)

## Future Improvements

* Incremental indexing for newly added images
* Batch embedding generation
* Metadata filtering
* GPU-accelerated FAISS indexing
* Drag-and-drop image uploads
* Cloud deployment support
* Hybrid text and image search

## License

This project is licensed under the MIT License.

Feel free to use, modify, and distribute this project for personal or commercial purposes.

## Contributing

Contributions, feature requests, and bug reports are welcome. Feel free to open an issue or submit a pull request.

## Acknowledgements

* OpenCLIP for multimodal embeddings
* FAISS for efficient vector similarity search
* Streamlit for the user interface
* PyTorch for deep learning support
