
import numpy as np
import os
import time
from PIL import Image

# --- GPU Configuration  ---
# Attempt to configure TensorFlow for GPU usage
try:
    import tensorflow as tf
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        # Prevent TensorFlow from allocating all GPU memory initially
        tf.config.experimental.set_memory_growth(physical_devices[0], True)
        print(f"--- Using GPU: {physical_devices[0]} ---")
    else:
        print("--- No GPU found or configured by TensorFlow, using CPU. ---")
except ImportError:
    print("--- TensorFlow not found. Install TensorFlow to use this script. ---")
    tf = None 
except Exception as e:
    print(f"--- Could not configure GPU memory growth: {e} ---")
    print("--- Proceeding with default GPU/CPU setup if TensorFlow is available. ---")
# --- End GPU Configuration ---

# Keras imports (use tf.keras if TensorFlow is primary)
try:
    from tensorflow import keras
    from tensorflow.keras import backend as K
    from tensorflow.keras.preprocessing.image import img_to_array
    from tensorflow.keras.applications import vgg19
    from tensorflow.keras.models import Model
    print("--- Using tf.keras imports. ---")
except ImportError:
    # Fallback for standalone Keras 
    print("--- Warning: Falling back to standalone Keras imports. tf.keras is preferred. ---")
    import keras
    from keras import backend as K
    from keras.preprocessing.image import img_to_array
    from keras.applications import vgg19 
    from keras.models import Model

from scipy.optimize import fmin_l_bfgs_b

# --- Configuration ---
# Define the *expected* path within the project structure
DEFAULT_VGG19_WEIGHTS_PATH = os.path.join('vgg_weights', 'vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5')

# --- Image Handling ---

def load_and_preprocess_image(image_path, target_size=None):
    """Loads and preprocesses an image for VGG19."""
    try:
        img = Image.open(image_path)
        if img.mode != 'RGB':
            img = img.convert('RGB') # Ensure image is RGB

        if target_size:
            width, height = img.size
            img_nrows = target_size[0]
            img_ncols = int(width * img_nrows / height)
            # Use ANTIALIAS for Pillow >= 9. Antialias is deprecated/removed later. Check your Pillow version.
            # For newer Pillow (>=10), use Resampling.LANCZOS
            try: # Handle Pillow version differences
                 resample_method = Image.Resampling.LANCZOS
            except AttributeError:
                 resample_method = Image.LANCZOS # Older Pillow versions

            img = img.resize((img_ncols, img_nrows), resample_method)
        else:
            img_nrows, img_ncols = img.height, img.width

        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        # vgg19.preprocess_input handles BGR conversion and mean subtraction specific to VGG
        img_array = vgg19.preprocess_input(img_array)
        return img_array, img_nrows, img_ncols
    except FileNotFoundError:
        print(f"ERROR: Image file not found at {image_path}")
        raise
    except Exception as e:
        print(f"ERROR: Could not load or preprocess image {image_path}: {e}")
        raise

def deprocess_image(x, img_nrows, img_ncols):
    """Converts a VGG-processed tensor back into a displayable image."""
    x = x.reshape((img_nrows, img_ncols, 3))

    # Remove VGG19 zero-center mean pixel values (magic numbers from VGG paper)
    x[:, :, 0] += 103.939
    x[:, :, 1] += 116.779
    x[:, :, 2] += 123.68

    # 'BGR'->'RGB'
    x = x[:, :, ::-1]
    x = np.clip(x, 0, 255).astype('uint8')
    return x

# --- Loss Functions ---

def gram_matrix(input_tensor):
    """Calculates the Gram matrix using TensorFlow operations."""
    if tf is None:
        raise ImportError("TensorFlow is required for Gram matrix calculation.")

    # Ensure input is a TF tensor if coming from Keras backend manipulation
    input_tensor = tf.convert_to_tensor(input_tensor)

    # Check tensor dimensions (expecting Batch, H, W, C or Batch, C, H, W)
    # We operate on the feature map part, assuming batch size 1 for calculation here
    if K.image_data_format() == 'channels_first':
        # Input shape: (1, channels, height, width) -> extract features (channels, height, width)
        # Permute to (height, width, channels) for easier reshaping
        features = tf.transpose(input_tensor[0], (1, 2, 0)) # H, W, C
    else: # channels_last
        # Input shape: (1, height, width, channels) -> extract features (height, width, channels)
        features = input_tensor[0] # H, W, C

    shape = tf.shape(features)
    # height = shape[0] # Not needed directly for gram calculation
    # width = shape[1]
    channels = shape[2]

    # Reshape to (height*width, channels)
    features_reshaped = tf.reshape(features, (-1, channels))

    # Calculate Gram matrix: transpose(features_reshaped) * features_reshaped
    # Result shape: (channels, channels)
    gram = tf.matmul(features_reshaped, features_reshaped, transpose_a=True)

    return gram


def get_content_loss(base_content, target):
    """Calculates the content loss (Mean Squared Error)."""
    # Ensure tensors are compatible (e.g., TF tensors)
    base_content = tf.convert_to_tensor(base_content)
    target = tf.convert_to_tensor(target)
    # Simple MSE scaled by 0.5 as in some literature
    return K.sum(K.square(target - base_content)) / 2.0


def get_style_loss(style, combination):
    """Calculates the style loss using Gram matrices."""
    # Gram matrices for the style reference and the combination image features
    S = gram_matrix(style)
    C = gram_matrix(combination)

    # Calculate loss based on MSE between Gram matrices
    # Normalization factor helps make weights less dependent on image size/layer depth
    shape = tf.shape(style) # Use shape of one of the inputs (e.g., style)
    if K.image_data_format() == 'channels_first':
        height, width = shape[2], shape[3]
        channels = shape[1]
    else: # channels_last
        height, width = shape[1], shape[2]
        channels = shape[3]

    size = tf.cast(height * width, tf.float32)
    num_channels = tf.cast(channels, tf.float32)

    # Gatys et al. normalization
    denominator = (4.0 * (num_channels ** 2) * (size ** 2))
    # Alternative normalization: denominator = (2.0 * num_channels * size)**2

    return K.sum(K.square(S - C)) / denominator


# --- Core Style Transfer Logic ---

# Cache for the VGG model to avoid reloading
_vgg_model_cache = {}
_outputs_dict_cache = {}

def load_vgg_model(input_tensor_shape, vgg19_weights_path):
    """Loads the VGG19 model or retrieves it from cache."""
    cache_key = vgg19_weights_path
    if cache_key not in _vgg_model_cache:
        print(f"--- Loading VGG19 model structure for shape {input_tensor_shape}... ---")
        # Define input tensor based on shape provided
        input_tensor = keras.Input(shape=input_tensor_shape[1:], name="vgg_input") # Exclude batch dim for Input layer

        # Build the VGG19 network
        # Keras/TF automatically uses CUDA via TensorFlow if available.
        try:
            model_base = vgg19.VGG19(input_tensor=input_tensor,
                                     include_top=False,
                                     weights=None) # Load weights AFTER structure is built
            print(f"--- Attempting to load weights from: {vgg19_weights_path} ---")
            model_base.load_weights(vgg19_weights_path)
            model_base.trainable = False # Freeze weights - crucial!
            print('--- VGG19 Model loaded and weights applied. Model frozen. ---')

            # Get outputs of intermediate layers needed for loss calculation
            outputs_dict = {layer.name: layer.output for layer in model_base.layers}
            # Create a new functional model that outputs the dictionary of intermediate layers
            feature_model = Model(inputs=model_base.input, outputs=outputs_dict, name="vgg19_feature_extractor")

            _vgg_model_cache[cache_key] = feature_model # Cache the feature extractor model
            # _outputs_dict_cache is not strictly needed now as the model outputs the dict
        except FileNotFoundError:
            print(f"--- ERROR: VGG19 weights file not found at '{vgg19_weights_path}' ---")
            print("--- Please download 'vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5' ---")
            print("--- and place it in the 'vgg_weights' directory. ---")
            raise # Re-raise the exception
        except Exception as e:
            print(f"--- ERROR: Failed to load VGG19 model or weights: {e} ---")
            # Provide more specific guidance based on common errors
            if 'file or directory' in str(e).lower():
                print(f"--- Check if the path '{vgg19_weights_path}' is correct and accessible. ---")
            elif ('OS Error' in str(e) or 'runtimeerror' in str(e).lower()) and 'truncated' in str(e).lower():
                 print("--- The weights file might be corrupted or incomplete. Try downloading it again. ---")
            raise # Re-raise the exception
    else:
        print("--- Using cached VGG19 feature extractor model. ---")
        feature_model = _vgg_model_cache[cache_key]

    return feature_model


# --- Evaluator Class (Needed for SciPy Optimizer) ---
class Evaluator(object):
    """
    Helper class passed to SciPy's L-BFGS optimizer.
    It computes loss and gradients in a single function call but returns them separately.
    """
    def __init__(self, loss_and_grads_fn, img_shape):
        self.loss_value = None
        self.grad_values = None
        self._loss_and_grads_fn = loss_and_grads_fn # TF function to compute loss & grads
        self._img_shape = img_shape # Full shape (1, H, W, C) or (1, C, H, W)

    def loss(self, x):
        # Called by L-BFGS to compute the loss value.
        # We compute both loss and grads here and cache grads for the next call.
        assert self.loss_value is None # Ensure it's called once per L-BFGS iteration step
        loss, grads = self._loss_and_grads_fn(x.reshape(self._img_shape))
        self.loss_value = loss.numpy() # Get NumPy value from TF tensor
        self.grad_values = grads.numpy().flatten().astype('float64') # Flatten and convert grads
        # print(f"  Loss eval: {self.loss_value:.2f}") # Debug
        return self.loss_value.astype('float64')

    def grads(self, x):
        # Called by L-BFGS *after* loss() to get the gradients.
        # We return the cached gradients computed during the loss() call.
        assert self.loss_value is not None # Ensure loss() was called first
        grad_values = np.copy(self.grad_values)
        # Reset cache for the next iteration
        self.loss_value = None
        self.grad_values = None
        # print("  Grads eval completed.") # Debug
        return grad_values


# --- Main Style Transfer Function ---
# Define TF function outside run_style_transfer for potential @tf.function optimization
@tf.function
def compute_loss_and_grads(combination_image, base_features_dict, style_features_dict,
                           feature_extractor_model, content_layers, style_layers,
                           content_weight, style_weight, img_nrows, img_ncols):
    """
    Computes total loss and gradients w.r.t the combination image using GradientTape.
    Decorated with @tf.function for potential graph optimization by TensorFlow.
    """
    with tf.GradientTape() as tape:
        # Ensure the tape watches the combination image
        tape.watch(combination_image)

        # Get features for the *current* combination image
        combination_features_dict = feature_extractor_model(combination_image)

        # --- Calculate Loss ---
        total_loss = tf.constant(0.0, dtype=tf.float32)

        # Content Loss
        content_loss = tf.constant(0.0, dtype=tf.float32)
        for layer_name in content_layers:
            base_content_feat = base_features_dict[layer_name]
            combination_content_feat = combination_features_dict[layer_name]
            content_loss += get_content_loss(base_content_feat, combination_content_feat)
        # Average loss over content layers (if multiple used)
        content_loss /= len(content_layers)
        total_loss += content_weight * content_loss

        # Style Loss
        style_loss = tf.constant(0.0, dtype=tf.float32)
        for layer_name in style_layers:
            style_ref_feat = style_features_dict[layer_name]
            combination_style_feat = combination_features_dict[layer_name]
            style_loss += get_style_loss(style_ref_feat, combination_style_feat)
        # Average loss over style layers
        style_loss /= len(style_layers)
        total_loss += style_weight * style_loss

        # Optional: Total Variation Loss (encourages smoothness)
        # tv_weight = 1e-5 # Example weight
        # tv_loss = tf.image.total_variation(combination_image) # Built-in TF function
        # total_loss += tv_weight * tf.reduce_mean(tv_loss)

    # Compute gradients of the total loss with respect to the combination image
    grads = tape.gradient(total_loss, combination_image)

    # Clip gradients (optional, can help stability)
    # grads = tf.clip_by_value(grads, -1.0, 1.0)

    return total_loss, grads


def run_style_transfer(base_image_path, style_image_path,
                       vgg19_weights_path=DEFAULT_VGG19_WEIGHTS_PATH,
                       iterations=100,
                       content_weight=1e3, # Often higher than style weight initially
                       style_weight=1e-2, # Adjusted based on normalization in loss
                       img_nrows=400):
    """
    Performs Neural Style Transfer using the optimization method.

    Args:
        base_image_path (str): Path to the content image.
        style_image_path (str): Path to the style image.
        vgg19_weights_path (str): Path to VGG19 weights file.
        iterations (int): Number of optimization iterations.
        content_weight (float): Weight for the content loss (alpha).
        style_weight (float): Weight for the style loss (beta).
        img_nrows (int): Target height to resize images to. Width is calculated.

    Returns:
        numpy.ndarray: The generated styled image as a NumPy array (RGB, 0-255), or None if failed.
        float: The final loss value.
    """
    if tf is None:
        print("ERROR: TensorFlow is required for run_style_transfer.")
        return None, float('inf')

    print("--- Starting Style Transfer Process ---")
    # --- 1. Load and Preprocess Images ---
    print("   Loading and preprocessing images...")
    try:
        base_img_processed, base_nrows, base_ncols = load_and_preprocess_image(base_image_path, target_size=(img_nrows, None))
        img_ncols = base_ncols # Use calculated width
        img_nrows = base_nrows # Use calculated height
        img_shape = base_img_processed.shape # (1, H, W, C) or (1, C, H, W)

        style_img_processed, _, _ = load_and_preprocess_image(style_image_path, target_size=(img_nrows, img_ncols))
    except Exception as e:
        print(f"   ERROR: Failed during image loading/preprocessing: {e}")
        return None, float('inf') 

    # --- 2. Build Model & Extract Features ---
    print("   Loading VGG19 feature extractor...")
    try:
        # Load the pre-trained VGG19 model (or get from cache)
        # Pass the shape of the processed images (excluding batch dim for Input layer)
        feature_extractor_model = load_vgg_model(img_shape, vgg19_weights_path)
    except Exception as e:
        print(f"   ERROR: Failed to load VGG model: {e}")
        return None, float('inf')

    print("   Extracting features for content and style images...")
   
    base_features_dict = feature_extractor_model(base_img_processed)
    style_features_dict = feature_extractor_model(style_img_processed)

    # Define layers for loss calculation
    content_layers = ['block5_conv2']
    style_layers = ['block1_conv1', 'block2_conv1', 'block3_conv1', 'block4_conv1', 'block5_conv1']
    print(f"   Using Content Layer(s): {content_layers}")
    print(f"   Using Style Layer(s): {style_layers}")

    # --- 3. Set up Optimization ---
    print("   Setting up optimizer variables...")
    # Initialize the image to be optimized (start with the content image)
    # Use tf.Variable for the image being optimized so GradientTape can track it
    combination_image = tf.Variable(base_img_processed, dtype=tf.float32, name="combination_image")

    # --- 4. Run Optimization Loop (L-BFGS) ---
    print(f"--- Starting L-BFGS optimization for {iterations} iterations... ---")
    start_time = time.time()
    best_loss = float('inf')
    best_img_arr = None # Store the best image data

    # Wrap the compute_loss_and_grads call for the Evaluator
    def loss_and_grads_fn_for_evaluator(img_variable):
        # This internal function adapts the main TF function for the evaluator
        return compute_loss_and_grads(
            img_variable, base_features_dict, style_features_dict,
            feature_extractor_model, content_layers, style_layers,
            content_weight, style_weight, img_nrows, img_ncols
        )

    # Initialize the Evaluator
    evaluator = Evaluator(loss_and_grads_fn_for_evaluator, img_shape)

    # Initial image data (flattened) for the optimizer
    x_opt = combination_image.numpy().flatten()

    for i in range(iterations):
        iter_start_time = time.time()

        x_opt, current_loss, info = fmin_l_bfgs_b(
            func=evaluator.loss,    # Function to minimize (computes loss)
            x0=x_opt,               # Current state (flattened image)
            fprime=evaluator.grads, # Function to compute gradients
            maxfun=20,              # Max function evaluations per iter (adjust as needed)
            maxiter=1,              # We control iterations externally
            disp=False              # Suppress internal L-BFGS messages (True for debug)
        )

        # Update the tf.Variable with the new optimized image data
        combination_image.assign(x_opt.reshape(img_shape))

        iter_end_time = time.time()
        print(f'   Iteration {i+1}/{iterations} - Loss: {current_loss:.2f} - Time: {iter_end_time - iter_start_time:.2f}s')
        

        if current_loss < best_loss:
            best_loss = current_loss
            best_img_arr = combination_image.numpy().copy() # Store the NumPy array

        # Handle potential errors/NaNs from optimizer
        if np.isnan(current_loss):
            print("   ERROR: Loss became NaN. Stopping optimization.")
            break

    end_time = time.time()
    print(f"--- Optimization finished in {end_time - start_time:.2f} seconds. ---")
    print(f"--- Best loss achieved: {best_loss:.2f} ---")

    # --- 5. Deprocess and Return Result ---
    if best_img_arr is not None:
        final_image_array = deprocess_image(best_img_arr, img_nrows, img_ncols)
        print("--- Image deprocessing complete. ---")
        return final_image_array, best_loss
    else:
        print("--- Warning: Optimization did not produce a valid best image. ---")
        last_state_img = deprocess_image(combination_image.numpy(), img_nrows, img_ncols)
        return last_state_img, best_loss #

