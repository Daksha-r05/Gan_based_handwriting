import torch
import argparse
import pickle as pkl
import numpy as np
from PIL import Image
from models.ScrabbleGAN import create_model
from config import Config
from utils.data_utils import WordMap

def generate_sentence(checkpoint_path, char_map_path, sentence):
    """Generate a sentence by stitching individual word images together"""
    
    # Load char_map
    with open(char_map_path, 'rb') as f:
        char_map = pkl.load(f)
    
    word_map = WordMap(char_map)
    
    # Create model
    config = Config
    model = create_model(config, char_map)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=config.device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    model.to(config.device)
    
    # Split sentence into words
    words = sentence.split()
    
    # Filter out characters not in char_map and generate images
    word_images = []
    
    for word in words:
        # Filter characters
        filtered_word = "".join([c for c in word if c in char_map])
        if not filtered_word:
            continue
            
        # Encode word
        encoded_word, word_len = word_map.encode([filtered_word])
        encoded_word = encoded_word.to(config.device)
        
        # Reshape to match expected format [batch, seq_len, 1]
        encoded_word = encoded_word.unsqueeze(-1)
        
        # Generate noise
        z = torch.randn(1, config.z_dim).to(config.device)
        
        # Generate image
        with torch.no_grad():
            fake_img = model.G(z, encoded_word)
        
        # Convert to numpy and denormalize
        img_np = fake_img[0, 0].cpu().numpy()
        img_np = ((img_np + 1) / 2 * 255).astype(np.uint8)
        
        # Convert to PIL Image
        img_pil = Image.fromarray(img_np, mode='L')
        word_images.append(img_pil)
    
    # Stitch images together with spacing
    if not word_images:
        print("No valid words to generate!")
        return None
    
    # Calculate total width and max height
    spacing = 20  # pixels between words
    total_width = sum(img.width for img in word_images) + spacing * (len(word_images) - 1)
    max_height = max(img.height for img in word_images)
    
    # Create blank canvas
    sentence_img = Image.new('L', (total_width, max_height), color=255)
    
    # Paste each word
    x_offset = 0
    for img in word_images:
        # Center vertically
        y_offset = (max_height - img.height) // 2
        sentence_img.paste(img, (x_offset, y_offset))
        x_offset += img.width + spacing
    
    return sentence_img

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--checkpoint', required=True, help='Path to model checkpoint')
    parser.add_argument('-m', '--char_map', required=True, help='Path to character map pickle file')
    parser.add_argument('-s', '--sentence', required=True, help='Sentence to generate')
    parser.add_argument('-o', '--output', default='generated_sentence.png', help='Output image path')
    
    args = parser.parse_args()
    
    print(f"Generating sentence: '{args.sentence}'")
    sentence_img = generate_sentence(args.checkpoint, args.char_map, args.sentence)
    
    if sentence_img:
        sentence_img.save(args.output)
        print(f"Sentence saved to: {args.output}")
        sentence_img.show()
    else:
        print("Failed to generate sentence")
