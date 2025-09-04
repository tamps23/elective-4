from flask import Flask, render_template, request, redirect, url_for, flash
import os
import numpy as np
from PIL import Image
import pickle
from werkzeug.utils import secure_filename
import shutil
from datetime import datetime

# Try to import sklearn as fallback if TensorFlow is too slow
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    import joblib
    USE_SKLEARN = True
    print("Using scikit-learn for fast training")
except ImportError:
    USE_SKLEARN = False
    print("Using basic classification")

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this'

# Configuration
UPLOAD_FOLDER = 'uploads'
TRAINING_FOLDER = 'training_data'
MODEL_PATH = 'fast_model.pkl'
CLASSES_PATH = 'classes.pkl'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Create directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(TRAINING_FOLDER, exist_ok=True)

# Global variables
classes = []
model = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image_simple(image_path, size=32):
    """Ultra-simple image processing for speed"""
    try:
        img = Image.open(image_path)
        img = img.convert('RGB')
        img = img.resize((size, size), Image.Resampling.NEAREST)  # Fastest resampling
        img_array = np.array(img).flatten()  # Flatten to 1D for simple ML
        return img_array / 255.0  # Normalize
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def create_simple_classifier():
    """Create ultra-fast classifier"""
    if USE_SKLEARN:
        return RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
    else:
        # Fallback to basic nearest neighbor
        return SimpleClassifier()

class SimpleClassifier:
    """Basic classifier if sklearn not available"""
    def __init__(self):
        self.X_train = None
        self.y_train = None
        
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        return self
        
    def predict_proba(self, X):
        if self.X_train is None:
            return np.zeros((len(X), len(classes)))
        
        predictions = []
        for x in X:
            # Simple distance-based classification
            distances = np.sum((self.X_train - x) ** 2, axis=1)
            closest_idx = np.argmin(distances)
            closest_class = self.y_train[closest_idx]
            
            # Create probability distribution
            proba = np.zeros(len(classes))
            proba[closest_class] = 0.9
            # Distribute remaining probability
            remaining = 0.1 / (len(classes) - 1)
            for i in range(len(classes)):
                if i != closest_class:
                    proba[i] = remaining
            predictions.append(proba)
        
        return np.array(predictions)

def load_classes():
    global classes
    if os.path.exists(CLASSES_PATH):
        with open(CLASSES_PATH, 'rb') as f:
            classes = pickle.load(f)
    return classes

def save_classes():
    with open(CLASSES_PATH, 'wb') as f:
        pickle.dump(classes, f)

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        try:
            if USE_SKLEARN:
                model = joblib.load(MODEL_PATH)
            else:
                with open(MODEL_PATH, 'rb') as f:
                    model = pickle.load(f)
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    return False

@app.route('/')
def index():
    load_classes()
    model_exists = os.path.exists(MODEL_PATH)
    return render_template('index.html', classes=classes, model_exists=model_exists)

@app.route('/add_class', methods=['POST'])
def add_class():
    class_name = request.form.get('class_name', '').strip()
    if class_name and class_name not in classes:
        classes.append(class_name)
        save_classes()
        class_dir = os.path.join(TRAINING_FOLDER, class_name)
        os.makedirs(class_dir, exist_ok=True)
        flash(f'Class "{class_name}" added!', 'success')
    elif class_name in classes:
        flash(f'Class "{class_name}" already exists!', 'warning')
    else:
        flash('Please provide a valid class name!', 'error')
    
    return redirect(url_for('index'))

@app.route('/upload_samples', methods=['POST'])
def upload_samples():
    class_name = request.form.get('class_name')
    files = request.files.getlist('sample_images')
    
    if not class_name or class_name not in classes:
        flash('Invalid class selected!', 'error')
        return redirect(url_for('index'))
    
    if not files or files[0].filename == '':
        flash('Please select images!', 'error')
        return redirect(url_for('index'))
    
    uploaded_count = 0
    class_dir = os.path.join(TRAINING_FOLDER, class_name)
    
    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{timestamp}_{filename}"
            file_path = os.path.join(class_dir, filename)
            
            try:
                # Save small version immediately
                img = Image.open(file.stream)
                img = img.convert('RGB')
                img = img.resize((32, 32), Image.Resampling.NEAREST)
                img.save(file_path, 'JPEG', quality=70)
                uploaded_count += 1
            except Exception as e:
                print(f"Error saving: {e}")
                continue
    
    flash(f'Uploaded {uploaded_count} images for "{class_name}"!', 'success')
    return redirect(url_for('index'))

@app.route('/train_model', methods=['POST'])
def train_model():
    global model
    
    if len(classes) < 2:
        flash('Need at least 2 classes!', 'error')
        return redirect(url_for('index'))
    
    try:
        print("Starting ultra-fast training...")
        
        # Prepare data quickly
        X_train = []
        y_train = []
        
        for class_idx, class_name in enumerate(classes):
            class_dir = os.path.join(TRAINING_FOLDER, class_name)
            if not os.path.exists(class_dir):
                continue
                
            image_files = [f for f in os.listdir(class_dir) if allowed_file(f)]
            if len(image_files) == 0:
                flash(f'No images for class "{class_name}"!', 'error')
                return redirect(url_for('index'))
            
            print(f"Loading {len(image_files)} images for {class_name}")
            
            for image_file in image_files:
                image_path = os.path.join(class_dir, image_file)
                img_array = preprocess_image_simple(image_path)
                if img_array is not None:
                    X_train.append(img_array)
                    y_train.append(class_idx)
        
        if len(X_train) == 0:
            flash('No valid training images found!', 'error')
            return redirect(url_for('index'))
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        print(f"Training data: {X_train.shape}, Labels: {y_train.shape}")
        
        # Train model (very fast)
        model = create_simple_classifier()
        model.fit(X_train, y_train)
        
        # Save model
        if USE_SKLEARN:
            joblib.dump(model, MODEL_PATH)
        else:
            with open(MODEL_PATH, 'wb') as f:
                pickle.dump(model, f)
        
        # Quick accuracy check
        if USE_SKLEARN and len(X_train) > 4:
            X_test, X_val, y_test, y_val = train_test_split(X_train, y_train, test_size=0.3, random_state=42)
            model.fit(X_test, y_test)
            predictions = model.predict(X_val)
            accuracy = accuracy_score(y_val, predictions)
            flash(f'Training completed! Accuracy: {accuracy:.1%}', 'success')
        else:
            flash('Training completed! Model ready for classification.', 'success')
        
        print("Training finished successfully!")
        
    except Exception as e:
        flash(f'Training error: {str(e)}', 'error')
        print(f"Error: {e}")
    
    return redirect(url_for('index'))

@app.route('/classify', methods=['POST'])
def classify_image():
    global model
    
    if 'image' not in request.files:
        flash('No image uploaded!', 'error')
        return redirect(url_for('index'))
    
    file = request.files['image']
    if file.filename == '' or not allowed_file(file.filename):
        flash('Invalid file!', 'error')
        return redirect(url_for('index'))
    
    # Load model if needed
    if model is None:
        if not load_model():
            flash('No trained model found!', 'error')
            return redirect(url_for('index'))
    
    try:
        # Process image directly from upload
        img = Image.open(file.stream)
        img = img.convert('RGB')
        img = img.resize((32, 32), Image.Resampling.NEAREST)
        img_array = np.array(img).flatten() / 255.0
        img_array = img_array.reshape(1, -1)  # Reshape for prediction
        
        # Predict
        probabilities = model.predict_proba(img_array)[0]
        predicted_class_idx = np.argmax(probabilities)
        confidence = probabilities[predicted_class_idx]
        predicted_class = classes[predicted_class_idx]
        
        result = {
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'all_predictions': {classes[i]: float(probabilities[i]) for i in range(len(classes))}
        }
        
        flash(f'Predicted: {predicted_class} ({confidence:.1%} confident)', 'success')
        return render_template('index.html', 
                             classes=classes, 
                             model_exists=True, 
                             classification_result=result)
        
    except Exception as e:
        flash(f'Classification error: {str(e)}', 'error')
        return redirect(url_for('index'))

@app.route('/reset_model', methods=['POST'])
def reset_model():
    global model, classes
    
    try:
        # Remove all files
        for file_path in [MODEL_PATH, CLASSES_PATH]:
            if os.path.exists(file_path):
                os.remove(file_path)
        
        if os.path.exists(TRAINING_FOLDER):
            shutil.rmtree(TRAINING_FOLDER)
        if os.path.exists(UPLOAD_FOLDER):
            shutil.rmtree(UPLOAD_FOLDER)
        
        # Recreate directories
        os.makedirs(TRAINING_FOLDER, exist_ok=True)
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        
        # Reset variables
        classes = []
        model = None
        
        flash('Everything reset!', 'success')
    except Exception as e:
        flash(f'Reset error: {str(e)}', 'error')
    
    return redirect(url_for('index'))

# Initialize
load_classes()
load_model()

if __name__ == '__main__':
    print("=" * 50)
    print("    ULTRA-FAST IMAGE CLASSIFIER")
    print("=" * 50)
    print("- Uses 32x32 images for speed")
    print("- Training takes 5-10 seconds")
    print("- Works with any image size")
    print("- No TensorFlow delays")
    print("=" * 50)
    print("URL: http://localhost:5000")
    print("=" * 50) 
    
    app.run(debug=True, host='0.0.0.0', port=5000)