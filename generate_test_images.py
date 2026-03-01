import numpy as np
from PIL import Image
from pathlib import Path

def make_palette_grid(colors, name):
    arr = np.zeros((32, 32, 4), dtype=np.uint8)
    n = len(colors)
    rows = 4
    cols = n // rows
    for i, rgb in enumerate(colors):
        y = (i // cols) * 8
        x = (i % cols) * 8
        arr[y:y+8, x:x+8, :3] = rgb
        arr[y:y+8, x:x+8, 3] = 255
    img = Image.fromarray(arr, 'RGBA')
    img.save(Path('source') / f'{name}.png')

# Blues & greens
blues_greens = [
    (0, 32, 128), (0, 128, 255), (0, 255, 128), (32, 255, 0),
    (0, 128, 64), (0, 255, 0), (64, 255, 128), (128, 255, 192),
    (0, 64, 128), (0, 192, 255), (0, 255, 192), (64, 255, 64),
    (0, 192, 128), (0, 255, 64), (128, 255, 128), (192, 255, 192)
]
make_palette_grid(blues_greens, 'test_blues_greens')

# Browns & oranges
browns_oranges = [
    (128, 64, 0), (192, 128, 64), (255, 128, 0), (255, 192, 64),
    (128, 96, 32), (192, 128, 32), (255, 160, 64), (255, 224, 128),
    (96, 64, 32), (160, 128, 64), (224, 160, 96), (255, 192, 128),
    (128, 96, 64), (192, 160, 96), (255, 224, 192), (255, 224, 160)
]
make_palette_grid(browns_oranges, 'test_browns_oranges')

# Purples & magentas
purples_magentas = [
    (128, 0, 128), (192, 64, 192), (255, 0, 255), (255, 128, 255),
    (96, 32, 128), (160, 64, 192), (224, 128, 255), (255, 192, 255),
    (64, 0, 128), (128, 64, 192), (192, 128, 255), (255, 192, 224),
    (128, 64, 128), (192, 128, 192), (255, 224, 255), (255, 224, 224)
]
make_palette_grid(purples_magentas, 'test_purples_magentas')

# Yellows & golds
yellows_golds = [
    (255, 255, 0), (255, 224, 64), (255, 192, 0), (255, 160, 64),
    (255, 224, 128), (255, 192, 64), (255, 160, 0), (255, 128, 64),
    (255, 255, 128), (255, 224, 192), (255, 192, 128), (255, 160, 192),
    (255, 255, 192), (255, 224, 255), (255, 192, 255), (255, 160, 255)
]
make_palette_grid(yellows_golds, 'test_yellows_golds')

# Grays & blacks
grays_blacks = [
    (0, 0, 0), (32, 32, 32), (64, 64, 64), (96, 96, 96),
    (128, 128, 128), (160, 160, 160), (192, 192, 192), (224, 224, 224),
    (255, 255, 255), (64, 64, 96), (96, 96, 128), (128, 128, 160),
    (160, 160, 192), (192, 192, 224), (224, 224, 255), (255, 255, 255)
]
make_palette_grid(grays_blacks, 'test_grays_blacks')

# Rainbow grid
rainbow = [
    (255, 0, 0), (255, 128, 0), (255, 255, 0), (128, 255, 0),
    (0, 255, 0), (0, 255, 128), (0, 255, 255), (0, 128, 255),
    (0, 0, 255), (128, 0, 255), (255, 0, 255), (255, 0, 128),
    (128, 128, 128), (192, 192, 192), (255, 255, 255), (0, 0, 0)
]
make_palette_grid(rainbow, 'test_rainbow_grid')
