#!/usr/bin/env python3
"""
Simple script to stitch word images into a sentence
Usage: python stitch_sentence.py word1.png word2.png word3.png -o output.png
"""
import argparse
from PIL import Image
import os

def stitch_images(image_paths, output_path, spacing=15):
    """Stitch multiple word images horizontally into a sentence"""
    
    # Load all images
    images = []
    for path in image_paths:
        if os.path.exists(path):
            images.append(Image.open(path).convert('L'))
        else:
            print(f"Warning: {path} not found, skipping")
    
    if not images:
        print("No valid images to stitch!")
        return
    
    # Calculate dimensions
    total_width = sum(img.width for img in images) + spacing * (len(images) - 1)
    max_height = max(img.height for img in images)
    
    # Create blank canvas (white background)
    sentence_img = Image.new('L', (total_width, max_height), color=255)
    
    # Paste each word image
    x_offset = 0
    for img in images:
        # Center vertically
        y_offset = (max_height - img.height) // 2
        sentence_img.paste(img, (x_offset, y_offset))
        x_offset += img.width + spacing
    
    # Save and show
    sentence_img.save(output_path)
    print(f"Sentence saved to: {output_path}")
    sentence_img.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Stitch word images into a sentence')
    parser.add_argument('images', nargs='+', help='Word image files to stitch')
    parser.add_argument('-o', '--output', default='sentence.png', help='Output filename')
    parser.add_argument('-s', '--spacing', type=int, default=15, help='Spacing between words in pixels')
    
    args = parser.parse_args()
    stitch_images(args.images, args.output, args.spacing)
