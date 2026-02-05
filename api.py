from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import base64
import zipfile
from io import BytesIO
from PIL import Image
import numpy as np
import pickle as pkl
import torch
from importlib import import_module
from utils.data_utils import WordMap
from utils.training_utils import ModelCheckpoint
from config import Config
from rnn_wrapper import RNNHandwritingGenerator

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend requests

# Global variables for ScrabbleGAN model
generator = None
word_map = None
config = None

# Global variable for RNN model
rnn_generator = None

def initialize_model():
    """Initialize both models at startup"""
    global generator, word_map, config, rnn_generator
    
    # Initialize ScrabbleGAN model
    print('\n=== Initializing ScrabbleGAN Model ===')
    checkpoint_path = 'weights/model_checkpoint_epoch_50.pth.tar'
    char_map_path = 'data/char_map.pkl'
    
    # Load char_map
    with open(char_map_path, 'rb') as f:
        char_map = pkl.load(f)
    
    word_map = WordMap(char_map)
    config = Config
    
    # Load ScrabbleGAN model
    print(f'Loading ScrabbleGAN model: {config.architecture}')
    model_type = import_module('models.' + config.architecture)
    create_model = getattr(model_type, 'create_model')
    model = create_model(config, char_map)
    model.to(config.device)
    model.eval()
    
    # Load checkpoint
    model_checkpoint = ModelCheckpoint(config=config)
    model, _, _, _ = model_checkpoint.load(model, epoch=None, checkpoint_path=checkpoint_path)
    
    generator = model
    print('ScrabbleGAN model loaded successfully!')
    
    # Initialize RNN model
    print('\n=== Initializing RNN Synthesis Model ===')
    rnn_checkpoint_path = 'weights/rnn/Epoch_46'
    
    try:
        rnn_generator = RNNHandwritingGenerator(
            checkpoint_path=rnn_checkpoint_path,
            device='cpu',
            bias=0.5
        )
        print('RNN model loaded successfully!')
    except Exception as e:
        print(f'Warning: Failed to load RNN model: {e}')
        print('RNN model will not be available.')
        rnn_generator = None
    
    print('\n=== All Models Initialized ===')

@app.route('/api/generate', methods=['POST'])
def generate_handwriting():
    """Generate handwriting from text input using selected model"""
    try:
        data = request.json
        text = data.get('text', '')
        model_type = data.get('model_type', 'scrabblegan')  # Default to ScrabbleGAN
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        if model_type == 'rnn':
            result = generate_with_rnn_internal(text)
        else:
            result = generate_with_scrabblegan_internal(text)
            
        if 'error' in result:
            return jsonify(result), result.get('status', 400)
            
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/generate_batch', methods=['POST'])
def generate_batch():
    """Generate a batch of handwriting images and return as ZIP"""
    try:
        data = request.json
        text = data.get('text', '')
        model_type = data.get('model_type', 'scrabblegan')
        count = min(int(data.get('count', 10)), 100)  # Max 100
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
            
        memory_file = BytesIO()
        with zipfile.ZipFile(memory_file, 'w') as zf:
            for i in range(count):
                if model_type == 'rnn':
                    result = generate_with_rnn_internal(text)
                else:
                    result = generate_with_scrabblegan_internal(text)
                
                if 'error' in result:
                    continue
                
                # Convert base64 back to image bytes
                img_data = base64.b64decode(result['sentence_image'].split(',')[1])
                zf.writestr(f"generation_{i+1}.png", img_data)
        
        memory_file.seek(0)
        return send_file(
            memory_file,
            mimetype='application/zip',
            as_attachment=True,
            download_name=f'handwriting_batch_{model_type}.zip'
        )
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def generate_with_scrabblegan_internal(text):
    """Internal helper for ScrabbleGAN generation"""
    # Split into words and filter
    words = text.split()
    filtered_words = []
    for word in words:
        filtered = "".join([c for c in word if c in word_map.char_map])
        if filtered:
            filtered_words.append(filtered)
    
    if not filtered_words:
        return {'error': 'No valid characters in text', 'status': 400}
    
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
    
    return {
        'success': True,
        'model_used': 'scrabblegan',
        'sentence_image': f'data:image/png;base64,{sentence_base64}',
        'word_images': word_images
    }


def generate_with_rnn_internal(text):
    """Internal helper for RNN Synthesis generation"""
    if rnn_generator is None:
        return {'error': 'RNN model not available', 'status': 500}
    
    try:
        # Generate handwriting image
        img = rnn_generator.generate_text(text, thickness=10)
        
        # Convert to base64
        buffered = BytesIO()
        img.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()
        
        return {
            'success': True,
            'model_used': 'rnn',
            'sentence_image': f'data:image/png;base64,{img_base64}',
            'word_images': []  # RNN generates continuous text, not individual words
        }
    except Exception as e:
        return {'error': f'RNN generation failed: {str(e)}', 'status': 500}


def generate_with_scrabblegan(text):
    # This function is now just a wrapper for backward compatibility or direct calls
    return jsonify(generate_with_scrabblegan_internal(text))


def generate_with_rnn(text):
    # This function is now just a wrapper for backward compatibility or direct calls
    return jsonify(generate_with_rnn_internal(text))

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok', 
        'scrabblegan_loaded': generator is not None,
        'rnn_loaded': rnn_generator is not None
    })

if __name__ == '__main__':
    initialize_model()
    app.run(host='0.0.0.0', port=8000, debug=True)
