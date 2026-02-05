"""
RNN Handwriting Generator Wrapper
Provides a unified interface for the RNN-based handwriting synthesis model.
"""

import os
import torch
from PIL import Image
from io import BytesIO
import numpy as np
from handwriting_synthesis.sampling import HandwritingSynthesizer


class RNNHandwritingGenerator:
    """Wrapper class for RNN-based handwriting synthesis model."""
    
    def __init__(self, checkpoint_path, device='cpu', bias=0.5):
        """
        Initialize the RNN handwriting generator.
        
        Args:
            checkpoint_path: Path to the pretrained model checkpoint directory
            device: Device to run the model on ('cpu' or 'cuda')
            bias: Probability bias for sampling (higher = cleaner, lower = more diverse)
        """
        self.device = torch.device(device)
        self.bias = bias
        self.checkpoint_path = checkpoint_path
        
        # Load the synthesizer
        print(f'Loading RNN model from: {checkpoint_path}')
        self.synthesizer = HandwritingSynthesizer.load(
            checkpoint_path, 
            self.device, 
            bias=self.bias
        )
        print('RNN model loaded successfully!')
    
    def generate_text(self, text, thickness=10):
        """
        Generate handwriting image from text.
        
        Args:
            text: Input text string to convert to handwriting
            thickness: Thickness of the handwriting strokes in pixels
            
        Returns:
            PIL.Image: Generated handwriting image
        """
        # Add sentinel space at the end as per RNN model convention
        text_with_sentinel = text + ' '
        
        # Encode the text
        c = self.synthesizer._encode_text(text_with_sentinel)
        
        # Generate handwriting with attention
        sampled_handwriting, phi = self.synthesizer.model.sample_means_with_attention(
            context=c, 
            steps=1500,  # Maximum steps for generation
            stochastic=True
        )
        
        # Undo normalization
        sampled_handwriting = sampled_handwriting.cpu()
        sampled_handwriting = self.synthesizer._undo_normalization(sampled_handwriting)
        
        # Convert to image
        img = self._strokes_to_image(sampled_handwriting, thickness=thickness)
        
        return img
    
    def _strokes_to_image(self, strokes, thickness=10):
        """
        Convert stroke data to PIL Image.
        
        Args:
            strokes: Tensor of shape (num_points, 3) containing (dx, dy, pen_up)
            thickness: Thickness of the strokes in pixels
            
        Returns:
            PIL.Image: Rendered handwriting image
        """
        # Convert to numpy
        strokes_np = strokes.numpy()
        
        # Convert deltas to absolute coordinates
        x = np.cumsum(strokes_np[:, 0])
        y = np.cumsum(strokes_np[:, 1])
        pen_up = strokes_np[:, 2]
        
        # Get bounding box with padding
        padding = 20
        min_x, max_x = x.min(), x.max()
        min_y, max_y = y.min(), y.max()
        
        # Calculate image dimensions
        width = int(max_x - min_x) + 2 * padding
        height = int(max_y - min_y) + 2 * padding
        
        # Ensure minimum size
        width = max(width, 100)
        height = max(height, 50)
        
        # Create white background image
        img = Image.new('L', (width, height), color=255)
        pixels = img.load()
        
        # Normalize coordinates to image space
        x_norm = ((x - min_x) + padding).astype(int)
        y_norm = ((y - min_y) + padding).astype(int)
        
        # Draw strokes
        for i in range(len(x_norm) - 1):
            if pen_up[i] < 0.5:  # Pen is down, draw line
                x0, y0 = x_norm[i], y_norm[i]
                x1, y1 = x_norm[i + 1], y_norm[i + 1]
                
                # Simple line drawing using Bresenham's algorithm
                self._draw_thick_line(pixels, x0, y0, x1, y1, thickness, width, height)
        
        return img
    
    def _draw_thick_line(self, pixels, x0, y0, x1, y1, thickness, width, height):
        """Draw a thick line on the pixel array."""
        # Bresenham's line algorithm with thickness
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        
        radius = thickness // 2
        
        while True:
            # Draw thick point
            for tx in range(-radius, radius + 1):
                for ty in range(-radius, radius + 1):
                    if tx*tx + ty*ty <= radius*radius:  # Circle check
                        px, py = x0 + tx, y0 + ty
                        if 0 <= px < width and 0 <= py < height:
                            pixels[px, py] = 0  # Black
            
            if x0 == x1 and y0 == y1:
                break
                
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy


def test_rnn_generator():
    """Test function to verify RNN generator works."""
    checkpoint_path = 'weights/rnn/Epoch_46'
    
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found at: {checkpoint_path}")
        return
    
    print("Initializing RNN generator...")
    generator = RNNHandwritingGenerator(checkpoint_path, device='cpu', bias=0.5)
    
    print("Generating handwriting for 'Hello World'...")
    img = generator.generate_text("Hello World", thickness=10)
    
    print(f"Generated image size: {img.size}")
    
    # Save test image
    output_path = 'test_rnn_output.png'
    img.save(output_path)
    print(f"Saved test image to: {output_path}")


if __name__ == '__main__':
    test_rnn_generator()
