
import os
import time
import io
import base64
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory, session
from werkzeug.utils import secure_filename
from PIL import Image

# Import the refactored style transfer function and default path
try:
    from style_transfer_logic import run_style_transfer, DEFAULT_VGG19_WEIGHTS_PATH
    print("--- Successfully imported style transfer logic. ---")
except ImportError as e:
    print(f"--- ERROR: Failed to import style_transfer_logic: {e} ---")
    print("--- Ensure 'style_transfer_logic.py' is in the current directory. ---")
    run_style_transfer = None 

# --- Configuration ---
UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
VGG_WEIGHTS_DIR = 'vgg_weights' # Directory where weights file should be
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
VGG_WEIGHTS_PATH = DEFAULT_VGG19_WEIGHTS_PATH # Path defined in style_transfer_logic

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 # 16MB upload limit
app.secret_key = os.urandom(24) # Generate a random secret key

# Create directories if they don't exist at startup
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs(VGG_WEIGHTS_DIR, exist_ok=True) # Ensure VGG directory exists

def allowed_file(filename):
    """Checks if the file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def encode_image_to_base64(image_path):
    """Reads an image file and encodes it to a Base64 string for HTML embedding."""
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    except Exception as e:
        print(f"Error encoding image {image_path} to base64: {e}")
        return None

@app.route('/', methods=['GET'])
def index():
    """Renders the main upload form."""
    # Check for VGG weights file on index load and flash a persistent warning if missing
    if not os.path.exists(VGG_WEIGHTS_PATH):
        flash((f"WARNING: VGG19 weights file not found at '{VGG_WEIGHTS_PATH}'. "
               "Please download 'vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5' "
               "and place it in the 'vgg_weights' directory. "
               "Style transfer will fail without it."), "error")
    return render_template('index.html')

@app.route('/style_transfer', methods=['POST'])
def perform_style_transfer():
    """Handles image uploads and initiates the style transfer process."""
    start_request_time = time.time()

    # --- Basic Checks ---
    if run_style_transfer is None:
         flash("FATAL: Style transfer module failed to load. Cannot proceed.", "error")
         return redirect(url_for('index'))

    if 'content_image' not in request.files or 'style_image' not in request.files:
        flash('Missing content or style image file.', 'error')
        return redirect(url_for('index'))

    content_file = request.files['content_image']
    style_file = request.files['style_image']

    # Get parameters from form, providing defaults
    try:
        iterations = int(request.form.get('iterations', 100))
        content_weight = float(request.form.get('content_weight', 1e3))
        style_weight = float(request.form.get('style_weight', 1e-2))
        img_nrows = int(request.form.get('resolution', 400)) 
    except ValueError:
         flash('Invalid parameter value (iterations, weights, resolution must be numbers).', 'error')
         return redirect(url_for('index'))

    if content_file.filename == '' or style_file.filename == '':
        flash('No file selected for content or style image.', 'error')
        return redirect(url_for('index'))

    if not (content_file and allowed_file(content_file.filename) and \
            style_file and allowed_file(style_file.filename)):
        flash('Invalid file type. Allowed types: png, jpg, jpeg, gif.', 'error')
        return redirect(url_for('index'))

    # --- VGG Weights Check ---
    if not os.path.exists(VGG_WEIGHTS_PATH):
         flash(f"ERROR: VGG19 weights not found at '{VGG_WEIGHTS_PATH}'. Cannot run style transfer. "
               "Download the weights file and place it in the 'vgg_weights' directory.", "error")
         return redirect(url_for('index'))

    # --- Save Uploaded Files ---
    timestamp = int(time.time() * 1000) 
    content_ext = content_file.filename.rsplit('.', 1)[1].lower()
    style_ext = style_file.filename.rsplit('.', 1)[1].lower()
    content_filename = secure_filename(f"content_{timestamp}.{content_ext}")
    style_filename = secure_filename(f"style_{timestamp}.{style_ext}")

    content_path = os.path.join(app.config['UPLOAD_FOLDER'], content_filename)
    style_path = os.path.join(app.config['UPLOAD_FOLDER'], style_filename)

    try:
        content_file.save(content_path)
        style_file.save(style_path)
        print(f"--- Uploaded content image saved to: {content_path} ---")
        print(f"--- Uploaded style image saved to: {style_path} ---")
    except Exception as e:
        flash(f"Error saving uploaded files: {e}", 'error')
        # Attempt cleanup
        if os.path.exists(content_path): os.remove(content_path)
        if os.path.exists(style_path): os.remove(style_path)
        return redirect(url_for('index'))

    # --- Run Style Transfer ---
    output_filename_base = f"result_{timestamp}"
    final_image_filename = f"{output_filename_base}.png" # Save result as PNG
    final_image_path = os.path.join(app.config['RESULTS_FOLDER'], final_image_filename)

    print(f"--- Starting style transfer. Output filename: {final_image_filename} ---")
    flash(f"Processing style transfer ({img_nrows}px height, {iterations} iterations)... This may take minutes.", "info")

    # Store paths in session to avoid passing them around or making them global
    session['content_path'] = content_path
    session['style_path'] = style_path
    session['result_path'] = final_image_path # Store expected result path


    generated_image_array = None
    final_loss = float('inf')
    process_time = 0
    try:
        # Ensure Keras/TF backend session is clear before running
        try:
            from tensorflow.keras import backend as K
            K.clear_session()
            print("--- Keras backend session cleared before running style transfer. ---")
        except Exception as bk_e:
            print(f"--- Warning: Could not clear Keras session: {bk_e} ---")


        start_process_time = time.time()
        generated_image_array, final_loss = run_style_transfer(
            base_image_path=content_path,
            style_image_path=style_path,
            vgg19_weights_path=VGG_WEIGHTS_PATH,
            iterations=iterations,
            content_weight=content_weight,
            style_weight=style_weight,
            img_nrows=img_nrows
        )
        process_time = time.time() - start_process_time
        print(f"--- Style transfer completed in {process_time:.2f} seconds. Final loss: {final_loss:.2f} ---")

        if generated_image_array is not None:
            # Save the final image
            img = Image.fromarray(generated_image_array)
            img.save(final_image_path)
            print(f"--- Generated image saved to: {final_image_path} ---")

            # Prepare data for the results page (use Base64 for originals)
            result_data = {
                'content_image_b64': encode_image_to_base64(content_path),
                'style_image_b64': encode_image_to_base64(style_path),
                'generated_image_filename': final_image_filename, # Pass filename for URL generation
                'loss': f"{final_loss:.2f}",
                'time': f"{process_time:.2f}",
                'iterations': iterations,
                'content_weight': content_weight,
                'style_weight': style_weight,
                'resolution': img_nrows
            }

            # Clean up uploaded files immediately after successful processing
            try:
                if os.path.exists(content_path): os.remove(content_path)
                if os.path.exists(style_path): os.remove(style_path)
                print("--- Cleaned up uploaded files. ---")
            except Exception as clean_e:
                print(f"--- Warning: Could not clean up uploaded files: {clean_e} ---")


            # Render the results page
            return render_template('result.html', result=result_data)
        else:
            flash("Style transfer process failed to generate an image.", "error")
            return redirect(url_for('index'))

    except Exception as e:
        import traceback
        traceback.print_exc() 
        flash(f"An error occurred during style transfer: {e}", 'error')
        try:
            if os.path.exists(content_path): os.remove(content_path)
            if os.path.exists(style_path): os.remove(style_path)
        except Exception as clean_e:
             print(f"--- Warning: Could not clean up uploaded files after error: {clean_e} ---")
        return redirect(url_for('index'))

    finally:
        try:
            from tensorflow.keras import backend as K
            K.clear_session()
            print("--- Keras backend session cleared after request finished. ---")
        except Exception as bk_e:
            print(f"--- Warning: Could not clear Keras session after request: {bk_e} ---")

        end_request_time = time.time()
        print(f"--- Total request time: {end_request_time - start_request_time:.2f} seconds. ---")


@app.route('/results/<filename>')
def get_result_image(filename):
    """Serves the generated image file from the results directory."""
    if '..' in filename or filename.startswith('/'):
        return "Invalid filename", 400
    try:
        return send_from_directory(app.config['RESULTS_FOLDER'], filename)
    except FileNotFoundError:
        flash(f"Result file '{filename}' not found. It might have been cleaned up or processing failed.", "error")
        return redirect(url_for('index'))


# --- Main Execution ---
if __name__ == '__main__':
    print("\n--- Starting Flask Development Server for Neural Style Transfer ---")
    print(f" ---> Upload folder: {os.path.abspath(UPLOAD_FOLDER)}")
    print(f" ---> Results folder: {os.path.abspath(RESULTS_FOLDER)}")
    print(f" ---> VGG weights expected at: {os.path.abspath(VGG_WEIGHTS_PATH)}")
    if not os.path.exists(VGG_WEIGHTS_PATH):
        print("\n !!! CRITICAL WARNING: VGG weights file NOT FOUND. !!!")
        print("     Style transfer WILL FAIL until you download")
        print("     'vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5'")
        print(f"    and place it in the '{os.path.abspath(VGG_WEIGHTS_DIR)}' directory.")
    print("\n ---> Flask app running at: http://127.0.0.1:5000/")
    print(" ---> Access the URL in your browser.")
    print(" ---> NOTE: Style transfer is computationally expensive and can take")
    print("      several minutes per request, especially without a GPU.")
    print("      The server will be blocked during this time.")
    print(" ---> Press CTRL+C to stop the server.\n")
    # Set host='0.0.0.0' to make it accessible on your network (use with caution)
    app.run(debug=False, host='127.0.0.1', port=5000) 
