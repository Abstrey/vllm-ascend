"""Render the 1P1D variant into an unused directory. No Docker daemon required."""
import argparse,json,pathlib,subprocess
P=pathlib.Path
a=argparse.ArgumentParser(description=__doc__)
a.add_argument('role',choices=['p','d'])
a.add_argument('package',type=P)
a.add_argument('site',type=P)
a.add_argument('out',type=P)
a.add_argument('--example',action='store_true')
o=a.parse_args()
src=P(__file__).resolve().parents[2]
root=o.package.resolve()
out=o.out.resolve()
site=json.loads(o.site.read_text())
site['paths'].update(source=str(src),xscale_so=str(root/'libxscale-rdmav34.so'),xscale_driver=str(root/'xscale.driver'))
if not o.example:
 for p in ('pool','compiler_cache','model'):
  if not P(site['paths'][p]).is_dir():raise ValueError('missing directory '+p)
if out.exists():raise FileExistsError(out)
import importlib.util
spec=importlib.util.spec_from_file_location('renderer',root/'render.py')
renderer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
import tempfile
with tempfile.TemporaryDirectory() as td:
 f=P(td)/'site.json';f.write_text(json.dumps(site))
 renderer.render_node(o.role,f,out,o.example)
roles=['meta','p0','proxy'] if o.role=='p' else ['decode']
for role in roles:
 folder=out/role
 f=folder/'docker-compose.json';cfg=json.loads(f.read_text())
 svc,=cfg['services'].values()
 cfg['name']=svc['container_name']='sfa50-1218-'+role
 mem,cpu={'p0':('420g',64),'decode':('640g',96),'meta':('12g',4),'proxy':('8g',8)}[role]
 svc["image"]=svc["image"].split("@")[0]
 svc.update(mem_limit=mem,memswap_limit=mem,cpus=cpu,pids_limit=8192)
 if role=='p0':svc['devices'] += [f'/dev/davinci{i}:/dev/davinci{i}' for i in range(8,16)]
 f.write_text(json.dumps(cfg,indent=2))
 if role=='meta':continue
 f,=(folder/'bundle').glob('*/serve.sh')
 s=f.read_text()
 def change(old,new):
  global s
  if old not in s:raise ValueError(old)
  s=s.replace(old,new)
 if role=='proxy':
  ip=site['nodes']['p']['api_ip']
  change(ip+' '+ip,ip);change('8230 8231','8230')
 else:
  change('--max-model-len 524288','--max-model-len 1048576')
  change('"pp_size":2','"pp_size":4');change('39,39','18,20,20,20')
 if role=='p0':
  change('--pipeline-parallel-size 2','--pipeline-parallel-size 4')
  change('ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7\n','ASCEND_RT_VISIBLE_DEVICES='+','.join(map(str,range(16)))+'\n')
 f.write_text(s)
 subprocess.run(['bash','-n',str(f)],check=True)
if o.role=='p':
 for name in ['p1','proxy-alt']:(out/name/'docker-compose.json').rename(out/name/'disabled.json')
print('1P1D:',roles)
