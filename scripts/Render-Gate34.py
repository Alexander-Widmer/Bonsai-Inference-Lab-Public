"""Regenerate five SVG figures and two telemetry tables from the public CSVs."""
from pathlib import Path
import csv,statistics as st
p=Path(__file__).resolve().parents[1]/'research'
data=list(csv.DictReader((p/'V43/results.csv').open()))
def mean(w,n,k):return st.mean(float(r[k]) for r in data if int(r['CapW'])==w and r['Profile']==n)
mint='#68edb4';blue='#56baff';muted='#b2c6d6';white='#f6fbff';bg='#0a1722'
def rect(x,y,w,h,col,r=5):
 s.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{col}"/>')
def text(x,y,msg,size=20,col=white,b=400,anchor='start'):
 s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" font-weight="{b}" text-anchor="{anchor}">{msg}</text>')
def begin(title,label,h):
 global s
 s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{h}" viewBox="0 0 1120 {h}" role="img"><title>{title}</title><g font-family="DejaVu Sans, sans-serif">']
 rect(0,0,1120,h,bg,22);text(42,44,label,17,mint,700);text(42,99,title,36,white,700)
def save(path):
 f=p/path;f.write_text('\n'.join(s+['</g></svg>'])+'\n',encoding='utf-8')
begin('Where the request time went','V43   /   200 W CAP    •    1,024 GENERATED TOKENS    •    MEAN OF SIX RUNS',495)
for x,col,label in [(43,blue,'Prompt processing'),(365,mint,'Decoding')]:
 rect(x,132,18,18,col);text(x+29,149,label,21)
text(1076,149,'Seconds  /  lower is better',18,muted,400,'end')
for i,(n,name) in enumerate(zip('ABC',['PrismML defaults','PrismML tuned','Gate34 tuned'])):
 y=184+80*i;text(43,y+31,n+'    '+name,19,white,700)
 x=267
 for k,col in [('PromptMs',blue),('DecodeMs',mint)]:
  val=mean(200,n,k)/1000;w=val*14.3
  rect(round(x,2),y,w,46,col,2);text(x+w/2,y+30,f'{val:.2f}',17,bg,700,'middle');x+=w
 text(x+15,y+31,f'{mean(200,n,"Seconds"):.2f} s',21,white,700)
text(43,433,'Bars show server timings. Totals include request overhead and exclude warmup.',20,muted)
text(43,468,'Tuning the official binary alone cut mean decode time from 42.63 s to 11.04 s.',20,mint,700)
save('V43/request-time.svg')
begin('Same eight rows, smaller groups','V42   /   SM86    •    FUSED GATE AND UP PROJECTIONS    •    FOUR OUTPUT COLUMNS',534)
for j,(x,col,label,rows) in enumerate([(42,blue,'Parent',4),(574,mint,'Gate34',2)]):
 rect(x,132,501,313,'#142839',14);text(x+24,176,label,25,col,700)
 for i in range(8):
  y=200+i*27
  if i%rows==0:rect(x+21,y-3,166,rows*27-2,col,4)
  for k in range(4):rect(x+25+k*40,y,37,19,'#142839',2)
 text(x+212,232,f'{8//rows} groups × {rows} rows',21,white,700)
 text(x+212,278,'Temporary array',18,muted)
 text(x+212,311,f'float dots[4][{rows}]',22,col,700)
 text(x+212,366,f'{rows*4} floats  ·  {rows*16} bytes',20)
text(42,485,'Illustration of row grouping only. Other dimensions are held constant.',19,muted)
text(42,514,'Array sizes describe source code. Actual register use depends on the compiler.',19,muted)
save('V42/row-groups.svg')
caps=(100,150,200)
names=['PrismML defaults','PrismML tuned','Gate34 tuned']
colors=[muted,blue,mint]
begin('GPU energy per completed request','V43   /   JOULES    •    PROMPT AND DECODE    •    LOWER IS BETTER',544)
for j,name in enumerate(names):
 x=42+355*j;rect(x,137,17,17,colors[j]);text(x+27,153,name)
for i,w in enumerate(caps):
 x=42+354*i;rect(x,184,328,292,'#142839',12)
 text(x+17,224,f'{w} W cap',24,white,700)
 for j,n in enumerate('ABC'):
  val=mean(w,n,'EnergyJ');y=248+j*48
  rect(x+17,y,val/3500*212,27,colors[j],4)
  text(x+308,y+21,f'{val:,.0f} J',18,colors[j],700,'end')
 pct=100*(1-mean(w,'C','EnergyJ')/mean(w,'A','EnergyJ'))
 text(x+17,431,f'{pct:.1f}% less energy',23,mint,700)
 text(x+17,458,'Gate34 vs defaults',17,muted)
text(42,516,'Six requests per bar. Each includes 2,797 input tokens and 1,024 generated tokens.',19,muted)
save('V43/energy.svg')
raw42=list(csv.DictReader((p/'V42/results.csv').open()))
begin('Gate34 vs parent, pair by pair','V42   /   DECODE RATE CHANGE    •    2,048 GENERATED TOKENS    •    ALL 30 PAIRS',469)
text(43,155,'Pair',19,muted)
for j in range(10):text(179+j*93,155,j+1,19,muted,400,'middle')
for i,w in enumerate(caps):
 y=176+i*65;text(43,y+34,f'{w} W',21,white,700)
 for j in range(10):
  g={r['Profile']:float(r['Generation']) for r in raw42 if int(r['CapW'])==w and int(r['Run'])==j+1}
  d=100*(g['gate34']/g['reference']-1)
  rect(135+j*93,y,88,54,('#ffb794' if d<0 else (mint if d>=3 else '#a7d9e9')),7)
  text(179+j*93,y+34,f'{d:+.2f}%',17,bg,700,'middle')
text(43,405,'Gate34 was faster in 28 pairs. Output hashes matched in all 30.',21,white,700)
text(43,440,'Odd pairs ran the parent first. Even pairs ran Gate34 first. Each comparison uses its own parent rate.',17,muted)
save('V42/pairs.svg')
for version,profiles,rows in [('V43','ABC',data),('V42',['reference','gate34'],raw42)]:
 table=['| Cap | Profile | GPU W | Core MHz | Memory MHz | GPU °C | Peak MiB | Power cap active | Thermal slowdown |','|---:|---|---:|---:|---:|---:|---:|---:|---:|']
 if version=='V43':
  begin('What the GPU actually drew','V43   /   RTX 3060 Ti    •    IN-REQUEST TELEMETRY    •    500 ms SAMPLING',641)
  for x,lab in [(41,'Cap'),(150,'Profile'),(384,'GPU power'),(771,'Core'),(929,'Temperature')]:text(x,150,lab,18,muted,700)
 for i,w in enumerate(caps):
  samples=list(csv.DictReader((p/version/f'gpu-{w}W.csv').open()))
  for j,n in enumerate(profiles):
   runs=[r for r in rows if r['Profile']==n and int(r['CapW'])==w]
   groups=[[s for s in samples if s['Sequence']==r['Sequence'] and 0<=float(s['relative_seconds'])<=float(r['Seconds'])] for r in runs]
   def avg(k):return st.mean(st.mean(float(s[k]) for s in group) for group in groups)
   flat=sum(groups,[]);total=len(flat)
   def active(*keys):return sum(any(s['clocks_event_reasons.'+k]=='Active' for k in keys) for s in flat)
   power,core,mem,temp=map(avg,['power.draw','clocks.gr','clocks.mem','temperature.gpu'])
   peak=max(float(s['memory.used']) for s in flat)
   table.append(f"| {w} W | {n} | {power:.1f} | {core:.0f} | {mem:.0f} | {temp:.1f} | {peak:.0f} | {active('sw_power_cap')}/{total} | {active('sw_thermal_slowdown','hw_thermal_slowdown')}/{total} |")
   if version=='V43':
    y=168+i*139+j*40
    if j==1:text(41,y+22,f'{w} W',20,white,700)
    text(150,y+22,names[j],19,colors[j],700)
    rect(384,y+3,250,22,'#233747');rect(384,y+3,power*1.25,22,colors[j])
    text(735,y+22,f'{power:.1f} W',19,white,400,'end')
    text(875,y+22,f'{core:,.0f} MHz',18,white,400,'end')
    text(1045,y+22,f'{temp:.1f} °C',19,white,400,'end')
 (p/version/'telemetry.md').write_text('# '+version+' · GPU measurements\n\n'+'\n'.join(table)+'\n\nEach request contributes equally to the averages. Peak memory is the maximum sampled GPU memory used during a request. Event counts show active samples divided by all in-request samples, including prompt processing. They do not measure exact durations. Thermal slowdown counts software or hardware indications. The GPU power limit is a ceiling. Board power excludes CPU and other system loads.\n\n[Request log](results.csv) · [100 W](gpu-100W.csv) · [150 W](gpu-150W.csv) · [200 W](gpu-200W.csv)\n',encoding='utf-8')
 if version=='V43':
  text(41,606,'Each bar averages six requests. The scale runs from 0 to 200 W. Caps were set manually.',18,muted)
  save('V43/hardware.svg')
