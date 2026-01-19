from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import base64
from io import BytesIO
from PIL import Image
import numpy as np
import pickle as pkl
import torch
from importlib import import_module
from utils.data_utils import WordMap
from utils.training_utils import ModelCheckpoint
from config import Config

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend requests

# Global variables for model
generator = None
word_map = None
config = None

def initialize_model():
    """Initialize the model once at startup"""
    global generator, word_map, config
    
    checkpoint_path = 'weights/model_checkpoint_epoch_50.pth.tar'
    char_map_path = 'data/char_map.pkl'
    
    # Load char_map
    with open(char_map_path, 'rb') as f:
        char_map = pkl.load(f)
    
    word_map = WordMap(char_map)
    config = Config
    
    # Load model
    print(f'Loading model: {config.architecture}')
    model_type = import_module('models.' + config.architecture)
    create_model = getattr(model_type, 'create_model')
    model = create_model(config, char_map)
    model.to(config.device)
    model.eval()
    
    # Load checkpoint
    model_checkpoint = ModelCheckpoint(config=config)
    model, _, _, _ = model_checkpoint.load(model, epoch=None, checkpoint_path=checkpoint_path)
    
    generator = model
    print('Model loaded successfully!')

@app.route('/api/generate', methods=['POST'])
def generate_handwriting():
    """Generate handwriting from text input"""
    try:
        data = request.json
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Split into words and filter
        words = text.split()
        filtered_words = []
        for word in words:
            filtered = "".join([c for c in word if c in word_map.char_map])
            if filtered:
                filtered_words.append(filtered)
        
        if not filtered_words:
            return jsonify({'error': 'No valid characters in text'}), 400
        
        # Generate images for each word
        word_images = []
        
        for word in filtered_words:
            # Encode word
            encoded_word, _ = word_map.encode([word])
            
            # Generate image
            with torch.no_grad():
                generator.forward_fake(z=None, fake_y=encoded_word, b_size=1)
            
            # Get image
            img = generator.fake_img[0, 0].cpu().numpy()
            
            # Denormalize from [-1, 1] to [0, 255]
            img_denorm = ((img + 1) / 2 * 255).astype(np.uint8)
            
            # Invert colors: white background, black text
            img_denorm = 255 - img_denorm
            
            # Convert to PIL
            pil_img = Image.fromarray(img_denorm, mode='L')
            
            # Convert to base64
            buffered = BytesIO()
            pil_img.save(buffered, format="PNG")
            img_base64 = base64.b64encode(buffered.getvalue()).decode()
            
            word_images.append({
                'word': word,
                'image': f'data:image/png;base64,{img_base64}'
            })
        
        # Stitch words together
        pil_images = []
        for word_data in word_images:
            img_data = base64.b64decode(word_data['image'].split(',')[1])
            pil_images.append(Image.open(BytesIO(img_data)))
        
        # Create sentence image
        spacing = 15
        total_width = sum(img.width for img in pil_images) + spacing * (len(pil_images) - 1)
        max_height = max(img.height for img in pil_images)
        
        sentence_img = Image.new('L', (total_width, max_height), color=255)
        x_offset = 0
        for img in pil_images:
            y_offset = (max_height - img.height) // 2
            sentence_img.paste(img, (x_offset, y_offset))
            x_offset += img.width + spacing
        
        # Convert sentence to base64
        buffered = BytesIO()
        sentence_img.save(buffered, format="PNG")
        sentence_base64 = base64.b64encode(buffered.getvalue()).decode()
        
        return jsonify({
            'success': True,
            'sentence_image': f'data:image/png;base64,{sentence_base64}',
            'word_images': word_images
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'model_loaded': generator is not None})

if __name__ == '__main__':
    initialize_model()
    app.run(host='0.0.0.0', port=8000, debug=True)
