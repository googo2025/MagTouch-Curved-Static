from pathlib import Path
import hashlib,json
def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path, item):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(item, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
