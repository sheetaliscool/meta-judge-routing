import json
import os

def load_cache(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

def save_cache(cache, path):
    json.dump(cache, open(path, "w"), indent=2)