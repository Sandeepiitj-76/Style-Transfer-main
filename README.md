# Neural Style Transfer with Flask Web UI

This project implements the Neural Style Transfer algorithm (based on the paper by Gatys et al.) using a pre-trained VGG19 network and provides a simple web interface built with Flask for users to upload content and style images and generate stylized results.

## Features

- Applies the style of one image to the content of another.
- Uses the optimization-based approach with a VGG19 model (pre-trained on ImageNet).
- Leverages TensorFlow 2 and Keras for tensor operations and model definition.
- Uses SciPy's L-BFGS optimizer to minimize the content and style loss.
- Provides a Flask web application for easy interaction:
  - Upload content image.
  - Upload style image.
  - Adjust parameters (iterations, weights, resolution).
  - View the original and generated images.
- GPU acceleration via CUDA (if TensorFlow is configured with GPU support and compatible hardware/drivers are present).
## Setup

Follow these steps to get started:

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/neural-style-transfer-flask.git  # Replace with your own URL
cd neural-style-transfer-flask
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
# Activate the environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
*This might take a while, especially for TensorFlow.*

### 4. Download VGG19 Weights
The style transfer process requires the pre-trained VGG19 weights (without the top classification layers):
1. Download `vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5` (~55 MB).
2. Place the file in the `vgg_weights/` directory:
   ```
   ./vgg_weights/vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5
   ```

### 5. GPU Setup (Optional but Highly Recommended)
For reasonable performance, use an NVIDIA GPU:
1. Install compatible NVIDIA drivers, CUDA Toolkit, and cuDNN.
2. Verify TensorFlow sees your GPU:
   ```bash
   python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
   ```
3. If a GPU is listed, TensorFlow will use it automatically. Otherwise, it will fall back to CPU (significantly slower).

## Running the Application

1. Ensure all setup steps are complete (especially the VGG weights).
2. Activate your virtual environment (if used).
3. Start the Flask server:
   ```bash
   python app.py
   ```
4. Open your browser and navigate to: `http://127.0.0.1:5000/`

## Usage

1. Upload a **Content Image** (the image whose structure you want to preserve).
2. Upload a **Style Image** (the artwork whose style you want to apply).
3. Adjust parameters if desired:
   - **Iterations:** Number of optimization steps (e.g., 50–200).
   - **Resolution:** Resize images to this height (px). Higher means better quality but more memory and compute.
   - **Content/Style Weight:** Balance between preserving content and adopting style.
4. Click **Apply Style** and wait for the process to complete.
5. View the original and stylized images on the results page.

> **Be Patient:** Style transfer can take from a minute (on a good GPU, low settings) to 10+ minutes (on CPU or high settings). The browser may appear unresponsive during processing.

## Important Notes

- **Performance:** Depends on hardware (CPU vs. GPU), resolution, and iterations.
- **Memory:** High resolutions require substantial RAM and GPU VRAM. Lower resolution if you encounter memory errors.
- **Synchronous Processing:** The Flask app runs transfers synchronously, blocking other requests. For production, consider an asynchronous task queue (e.g., Celery with Redis/RabbitMQ).
- **VGG Weights:** The app will **not** work without the correct VGG19 weights in `vgg_weights/`.

## Project Structure

```
neural-style-transfer-flask/
├── app.py                     # Flask application main file
├── style_transfer.py    # Core neural style transfer logic
├── README.md                  # Project documentation (this file)
├── .gitignore                 # Git ignore rules
├── templates/                 # HTML templates for Flask
│   ├── index.html
│   └── result.html

```

