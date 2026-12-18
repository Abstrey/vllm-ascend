"""Fetch pinned files on a connected host or verify and unpack offline."""
import argparse, hashlib, json, pathlib, subprocess, zipfile, shutil, tempfile
P=pathlib.Path
cfg=json.loads((P(__file__).parent/'release.json').read_text())
a=argparse.ArgumentParser(description=__doc__)
a.add_argument('action',choices=['fetch','verify','unpack'])
a.add_argument('role',choices=['p','d','both'])
a.add_argument('cache',type=P)
a.add_argument('--dest',type=P)
o=a.parse_args()
if o.action=='unpack' and (o.role=='both' or not o.dest or o.dest.exists()):
 a.error('unpack requires p or d and an unused --dest')
def verify(p,h):
 d=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):d.update(b)
 if d.hexdigest()!=h:raise SystemExit('SHA-256 mismatch: '+str(p))
 print('OK',p.name)
for name,h in cfg['assets'].items():
 if o.role!='both' and name.endswith('.tar') and '-'+o.role+'-' not in name:continue
 p=o.cache/name
 if not p.exists() and o.action=='fetch':
  o.cache.mkdir(parents=True,exist_ok=True)
  with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
   subprocess.run(['gh','release','download',cfg['tag'],'-R','Abstrey/private-deps','-p',name,'-D',tmp],check=True)
   verify(P(tmp)/name,h)
   (P(tmp)/name).replace(p)
 verify(p,h)
if o.action=='unpack':
 o.dest.mkdir(mode=0o700,parents=True)
 with zipfile.ZipFile(o.cache/cfg['zip']) as z:
  for e in z.infolist():
   parts=P(e.filename).parts
   if parts[0]!=cfg['root'] or '..' in parts:raise ValueError(e.filename)
   if e.is_dir():continue
   f=o.dest.joinpath(*parts[1:]);f.parent.mkdir(parents=True,exist_ok=True)
   with z.open(e) as src,f.open('xb') as dst:shutil.copyfileobj(src,dst)
 subprocess.run(['sha256sum','--quiet','--strict','-c','SHA256SUMS'],cwd=o.dest,check=True)
 if cfg['zip'].startswith('c1'):
  kit='c1-h18-'+o.role+'-1218.tar'
  shutil.copyfile(o.cache/kit,o.dest/'build'/kit)
 else:
  with zipfile.ZipFile(o.cache/'c1-1218.zip') as z:
   for name in ['libxscale-rdmav34.so','xscale.driver']:
    (o.dest/name).write_bytes(z.read('C1-optimized/sdk/rdma/'+name))
