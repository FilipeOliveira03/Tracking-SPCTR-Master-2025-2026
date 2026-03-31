import pickle
import numpy as np

# Carregar o ficheiro
with open('tapvid_davis.pkl', 'rb') as f:
    data = pickle.load(f)


# 1. Verificar o tipo principal (Geralmente é um dicionário ou lista)
print(f"Tipo de dado principal: {type(data)}")

# 2. Ver as chaves (se for um dicionário)
if isinstance(data, dict):
    print(f"Chaves no dataset: {list(data.keys())}")

    # Vamos espreitar o primeiro vídeo/exemplo
    first_key = list(data.keys())[0]
    sample = data[first_key]

    print(f"\n--- Estrutura de um exemplo ('{first_key}'): ---")
    for k, v in sample.items():
        if isinstance(v, np.ndarray):
            print(f"- {k}: {type(v)} | Shape: {v.shape}")
        else:
            print(f"- {k}: {type(v)}")

'''

Tipo de dado principal: <class 'dict'>
Chaves no dataset: ['goat', 'car-roundabout', 'motocross-jump', 'breakdance', 'drift-chicane', 'drift-straight', 'judo', 'soapbox', 'dogs-jump', 'parkour', 'india', 'pigs', 'cows', 'gold-fish', 'paragliding-launch', 'camel', 'blackswan', 'dog', 'bike-packing', 'shooting', 'lab-coat', 'kite-surf', 'bmx-trees', 'dance-twirl', 'car-shadow', 'libby', 'scooter-black', 'mbike-trick', 'loading', 'horsejump-high']

--- Estrutura de um exemplo ('goat'): ---
- points: <class 'numpy.ndarray'> | Shape: (5, 90, 2)
- occluded: <class 'numpy.ndarray'> | Shape: (5, 90)
- video: <class 'numpy.ndarray'> | Shape: (90, 480, 854, 3)

Process finished with exit code 0

'''
