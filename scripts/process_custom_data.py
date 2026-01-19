import cv2
import numpy as np
import pytesseract
import os
import pickle as pkl
from tqdm import tqdm
import glob

# Configure Tesseract path if necessary
# pytesseract.pytesseract.tesseract_cmd = r'/usr/local/bin/tesseract'

def process_page(img_path, target_img_h=32, target_char_w=16):
    """
    Segments a full page into word-level crops and OCRs them.
    """
    img = cv2.imread(img_path)
    if img is None:
        return []
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Binarization
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    
    # Dilation to connect letters into words
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    dilate = cv2.dilate(thresh, kernel, iterations=2)
    
    # Find contours
    cnts = cv2.findContours(dilate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    
    results = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        
        # Filter out very small or very large boxes (noise/lines)
        if h < 20 or w < 20 or w > 1000 or h > 500:
            continue
            
        roi = gray[y:y+h, x:x+w]
        
        # OCR the crop
        # psm 7: Treat the image as a single text line.
        text = pytesseract.image_to_string(roi, config='--psm 7').strip()
        
        # Clean text (allow only a-z, A-Z)
        text = "".join([c for c in text if c.isalpha()])
        
        if len(text) > 0:
            # Resize image as per ScrabbleGAN requirements
            # Height = 32, Width = char_w * label_len
            try:
                curr_h, curr_w = roi.shape
                modified_w = int(curr_w * (target_img_h / curr_h))
                
                # Rescale and Resize
                img_resize_w = len(text) * target_char_w
                roi_resized = cv2.resize(roi, (img_resize_w, target_img_h))
                
                results.append((text, roi_resized))
            except Exception:
                continue
                
    return results

def main():
    data_dir = './data/data-anndl'
    output_pkl = './data/IAM_tr_data.pkl'
    
    all_word_data = {}
    char_set = set()
    
    # Find all PNG files
    img_files = glob.glob(os.path.join(data_dir, '**/*.png'), recursive=True)
    print(f"Found {len(img_files)} page images.")
    
    # Limit processing for initial run if needed
    limit = 300 
    img_files = img_files[:limit]
    
    print(f"Processing {len(img_files)} pages...")
    
    count = 0
    for img_path in tqdm(img_files):
        page_results = process_page(img_path)
        page_id = os.path.basename(img_path).replace('.png', '')
        
        for i, (text, img) in enumerate(page_results):
            word_id = f"{page_id}_{i}"
            all_word_data[word_id] = [text, img]
            for char in text:
                char_set.add(char)
            count += 1
            
    print(f"Extracted {count} words.")
    
    # Create char map
    chars = sorted(list(char_set))
    char_map = {char: idx + 1 for idx, char in enumerate(chars)}
    char_map['<BLANK>'] = 0
    num_chars = len(char_map)
    
    # Convert labels in word_data to indices
    final_word_data = {}
    for w_id, (text, img) in all_word_data.items():
        label_indices = [char_map[c] for c in text]
        final_word_data[w_id] = [label_indices, img]
        
    # Save to pkl
    with open(output_pkl, 'wb') as f:
        pkl.dump({
            'word_data': final_word_data,
            'char_map': char_map,
            'num_chars': num_chars
        }, f, protocol=pkl.HIGHEST_PROTOCOL)
        
    print(f"Dataset saved to {output_pkl}")
    print(f"Number of characters: {num_chars}")
    print(f"Characters: {''.join(chars)}")

if __name__ == "__main__":
    main()
