"""Fetch raw finite-element bundles by site, validating both archive and member SHA-256."""
from pathlib import Path
import argparse, hashlib, json, shutil, urllib.request, zipfile

ROOT=Path(__file__).resolve().parents[1]
ASSETS='https://github.com/googo2025/MagTouch-Curved-Static/releases/download/v2.0.0/'
def sha(f):
    with f.open('rb') as s:
        return hashlib.file_digest(s,'sha256').hexdigest()

def fetch(entry,folder,sites):
    name=entry['file']
    if name!=Path(name).name or not name.startswith('states-') or not name.endswith('.zip'):
        raise ValueError('Invalid filename')
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/name
    if not path.exists():
        import tempfile
        with tempfile.NamedTemporaryFile(dir=folder,delete=False) as out:
            tmp=Path(out.name)
            try:
                with urllib.request.urlopen(ASSETS+name,timeout=180) as stream:
                    shutil.copyfileobj(stream,out)
                out.close()
                if tmp.stat().st_size!=entry['size'] or sha(tmp)!=entry['sha256']:
                    raise ValueError('Download failed checksum')
                tmp.replace(path)
            finally:
                out.close()
                tmp.unlink(missing_ok=True)
    if path.stat().st_size!=entry['size'] or sha(path)!=entry['sha256']:
        raise ValueError('Existing file failed checksum. Inspect it before retrying.')
    with zipfile.ZipFile(path) as z:
        pins={k:v for v,k in (x.split('  ',1)for x in z.read('SHA256SUMS').decode().splitlines())}
        names=['mesh','transfer','fixed_nodes']+['load_'+str(k) for k in range(4)]
        for site in sites:
            if site not in entry['sites'] or Path(site).name!=site:
                raise ValueError('Unknown site')
            dest=folder/'states'/site
            dest.mkdir(parents=True,exist_ok=True)
            if not dest.resolve().is_relative_to(folder.resolve()):
                raise ValueError('Unsafe destination')
            for leaf in names:
                key=f'states/{site}/{leaf}.npz'
                file=dest/(leaf+'.npz')
                if file.is_symlink():raise ValueError('Symlink at destination')
                if not file.exists():
                    data=z.read(key)
                    if hashlib.sha256(data).hexdigest()!=pins[key]:raise ValueError(key)
                    with file.open('xb') as out:out.write(data)
                if sha(file)!=pins[key]:raise ValueError(key)
            print('Verified',dest,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    q=p.add_mutually_exclusive_group(required=True)
    q.add_argument('--site')
    q.add_argument('--all',action='store_true',help='About 31.2 GB of volumes plus extracted files')
    a=p.parse_args()
    ix=json.loads((ROOT/'data/finite_state_index.json').read_text())
    if a.site and not any(a.site in f['sites'] for f in ix):p.error('See data/finite_state_index.json for valid sites')
    for item in ix:
        if a.all or a.site in item['sites']:
            fetch(item,a.output,item['sites'] if a.all else [a.site])
