import csv, json, time, pathlib, threading, subprocess, re, collections, os
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
ROOT=pathlib.Path(r'C:\LocalAI\Bonsai27B'); HERE=pathlib.Path(__file__).parent
lock=threading.Lock(); history=collections.deque(maxlen=600); rates=collections.deque(maxlen=600); state={}; errors={}
fields='timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.gr,clocks.mem,power.limit,pstate'.split(',')
DATA=HERE.parent/'LocalData'; CONFIG=HERE.parent/'config'/'Models.ini'
out=DATA/'Monitoring'/time.strftime('%Y-%m-%d_%H-%M-%S'); out.mkdir(parents=True,exist_ok=True)
def gpu():
 try:
  p=subprocess.Popen(['nvidia-smi','--query-gpu='+','.join(fields),'--format=csv,noheader,nounits','-l','1'],stdout=subprocess.PIPE,text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  with (out/'GPU.csv').open('w',newline='',encoding='utf-8') as f:
   w=csv.writer(f); w.writerow(fields)
   for line in p.stdout:
    row=next(csv.reader([line],skipinitialspace=True));
    if len(row)!=len(fields): continue
    w.writerow(row); f.flush(); d=dict(zip(fields,row)); d['time']=time.time()
    with lock: history.append(d)
  errors['gpu']='nvidia-smi stopped'
 except Exception as e: errors['gpu']=str(e)
def tail():
 path=None; f=None
 while True:
  try:
   latest=max([*(DATA/'Logs').glob('Router_*.log'),*(DATA/'Tuning').glob('*/*-stderr.log'),*(DATA/'Tuning').glob('*/*-stdout.log')],key=lambda p:p.stat().st_mtime,default=None)
   if latest and latest!=path:
    if f: f.close()
    path=latest; f=path.open(encoding='utf-8',errors='replace')
    with lock:
     rates.clear(); state['model']=path.name.rsplit('-',1)[0] if path.parent.parent.name=='Tuning' else 'Router'; state['log']=str(path)
   if f:
    while (line:=f.readline()):
     m=re.search(r'spawning server instance with name=(\S+)',line)
     if m:
      with lock: state['model']=m[1]
     m=re.search(r'n_gen\s*=\s*(\d+),\s*tg\s*=\s*([\d.]+) t/s,\s*tg_3s\s*=\s*([\d.]+)',line)
     if m:
      d=dict(time=time.time(),tokens=int(m[1]),average=float(m[2]),recent=float(m[3]),model=state.get('model','unknown'))
      with lock: rates.append(d)
      with (out/'Inference.jsonl').open('a',encoding='utf-8') as o: o.write(json.dumps(d)+'\n')
     if re.search('draft|accept|cache|buffer|eval time|spawning server',line,re.I):
      with (out/'Runtime.log').open('a',encoding='utf-8') as o: o.write(line)
  except Exception as e: errors['log']=str(e)
  time.sleep(1)
def results():
 sessions=[]
 for kind in ('Benchmarks','Tuning'):
  for folder in (DATA/kind).glob('*'):
   if not folder.is_dir(): continue
   p=folder/'Results.csv'
   if not p.exists() and not list(folder.glob('*-config.json')): continue
   sessions.append((folder.name,kind,folder,p))
 sessions.sort(reverse=True)
 data=[]
 for name,kind,folder,p in sessions[:30]:
  try:
   with p.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
  except OSError: rows=[]
  if kind=='Tuning':
   rows=[dict(Model=r.get('Profile'),Run=r.get('Run'),CompletionTokens=r.get('Tokens'),GenerationTokensPerSecond=r.get('Generation'),DurationSeconds=r.get('Seconds'),Status=r.get('Status'),Error=r.get('Error')) for r in rows]
  data.append(dict(id=kind+'/'+name,kind=kind,rows=rows))
 return data
class Handler(BaseHTTPRequestHandler):
 def do_GET(self):
  if self.path=='/api':
   with lock: data=dict(gpu=list(history),rates=list(rates),state=dict(state),errors=dict(errors))
   data['sessions']=results(); data['results']=data['sessions'][0]['rows'] if data['sessions'] else [];  data['config']=CONFIG.read_text(encoding='utf-8-sig',errors='replace') if CONFIG.exists() else ''
   b=json.dumps(data).encode(); typ='application/json'
  elif self.path=='/': b=(HERE/'Dashboard.html').read_bytes(); typ='text/html; charset=utf-8'
  else: self.send_error(404); return
  self.send_response(200); self.send_header('Content-Type',typ); self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
 def log_message(self,*a): pass
if __name__=='__main__':
 for fn in (gpu,tail): threading.Thread(target=fn,daemon=True).start()
 print('Dashboard: http://127.0.0.1:8090 | Logs:',out,flush=True)
 ThreadingHTTPServer(('127.0.0.1',8090),Handler).serve_forever()
