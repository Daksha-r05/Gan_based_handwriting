import pickle as pkl
import numpy as np
import os

def create_dummy_data():
    dataset = 'RIMES'
    partition = 'tr'
    out_name = f'./data/{dataset}_{partition}_data.pkl'
    
    if not os.path.exists('./data'):
        os.makedirs('./data')
        
    char_map = {chr(i): i - 96 for i in range(97, 123)} # a-z
    char_map['<BLANK>'] = 0
    num_chars = len(char_map)
    
    word_data = {}
    for i in range(10): # 10 dummy images
        img_id = f'dummy_{i}'
        label = [char_map['a'], char_map['b'], char_map['c']]
        img = np.random.randint(0, 256, (32, 16 * len(label)), dtype=np.uint8)
        word_data[img_id] = [label, img]
        
    with open(out_name, 'wb') as f:
        pkl.dump({'word_data': word_data,
                  'char_map': char_map,
                  'num_chars': num_chars}, f, protocol=pkl.HIGHEST_PROTOCOL)
    
    print(f"Created dummy data at {out_name}")

if __name__ == '__main__':
    create_dummy_data()
