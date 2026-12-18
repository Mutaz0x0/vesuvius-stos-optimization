"""Retrieve the exact public inputs used for the PHerc1667 run."""
from pathlib import Path
from urllib.request import urlopen
import os,hashlib,subprocess,shutil
os.chdir(Path(__file__).resolve().parent)
def get(url,path,digest):
    path=Path(path)
    if not path.exists():
        with urlopen(url,timeout=180) as r: b=r.read()
        if hashlib.sha256(b).hexdigest()!=digest: raise ValueError(url)
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(b)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest: raise ValueError(path)
for line in Path("sources.txt").read_text().splitlines():
    digest,path,url=line.split()
    get(url,path,digest)
d=Path('vesuvius/ink_detection/stos')
original=(d/'infer.py').read_bytes()
try:
    subprocess.run(['git','apply','-p3','low-memory.patch'],check=True)
    (d/'infer.py').replace(d/'fast.py')
finally:
    (d/'infer.py').write_bytes(original)
