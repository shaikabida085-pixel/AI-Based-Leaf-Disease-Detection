from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from werkzeug.utils import secure_filename
import json

# =======================
# CONFIG
# =======================
UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
IMG_SIZE = (224, 224)
PLOT_DIR = "plots"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# =======================
# LOAD MODEL
# =======================
model = load_model("tomato_mobilenetv2.keras")
classes = ['bacterial spot','early blight','healthy','late blight',
           'leaf mold','septoria leaf spot','spider mites two-spotted spider mite',
           'target spot','tomato mosaic virus','tomato yellow leaf curl virus']
import cv2
import tensorflow as tf

def get_gradcam(model, img_path, last_conv_layer_name=None):
    """
    Generate Grad-CAM heatmap and overlay on original image.
    Returns path to Grad-CAM image.
    """
    # Load image
    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Auto-detect last conv layer if not provided
    if not last_conv_layer_name:
        for layer in reversed(model.layers[0].layers):
            if "conv" in layer.name:
                last_conv_layer_name = layer.name
                break

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        top_class = tf.argmax(predictions[0])
        loss = predictions[:, top_class]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = np.maximum(heatmap, 0) / (np.max(heatmap)+1e-8)

    # Resize heatmap and apply color
    heatmap = cv2.resize(heatmap.numpy(), (224,224))
    heatmap = np.uint8(255*heatmap)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Original image
    original = cv2.imread(img_path)
    original = cv2.resize(original, (224,224))
    superimposed_img = cv2.addWeighted(original, 0.6, heatmap_color, 0.4, 0)

    # Save Grad-CAM image
    gradcam_path = img_path.replace(".","_gradcam.")
    cv2.imwrite(gradcam_path, superimposed_img)

    return gradcam_path

# =======================
# LOAD TRAINING HISTORY
# =======================
import os

# Load training history if available
history_file = "training_history.json"
if os.path.exists(history_file):
    import json
    with open(history_file) as f:
        training_history = json.load(f)
else:
    training_history = None  # Graceful fallback

# =======================
# HELPER FUNCTIONS
# =======================
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = x / 255.0

    preds = model.predict(x)[0]
    class_idx = np.argmax(preds)
    confidence = preds[class_idx]

    # Return top 3 predictions
    top3_idx = preds.argsort()[-3:][::-1]
    top3 = [(classes[i], round(float(preds[i]*100),2)) for i in top3_idx]

    return classes[class_idx], round(float(confidence*100),2), top3

# =======================
# ROUTES
# =======================
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    top3 = None
    uploaded_file = None

    if request.method == "POST":
        if 'file' not in request.files:
            result = "No file part"
        file = request.files['file']
        if file.filename == '':
            result = "No selected file"
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            uploaded_file = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(uploaded_file)

            pred_class, confidence, top3 = predict_image(uploaded_file)
            result = f"{pred_class} ({confidence}%)"

    # Pass training plots to template
    from flask import url_for

    accuracy_plot = url_for('static', filename='plots/accuracy.png')
    loss_plot = url_for('static', filename='plots/loss.png')

    return render_template(
        "index.html",
        result=result,
        uploaded_file=uploaded_file,
        top3=top3,
        accuracy_plot=accuracy_plot,
        loss_plot=loss_plot
    )

if __name__ == "__main__":
    app.run(debug=True)
