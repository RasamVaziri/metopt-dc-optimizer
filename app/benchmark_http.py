import sys,platform,time,threading,json,statistics,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from src.web_game import GameHTTPHandler,ThreadingHTTPServer
from http.client import HTTPConnection
s=ThreadingHTTPServer(('127.0.0.1',0),GameHTTPHandler);t=threading.Thread(target=s.serve_forever,daemon=True);t.start()
try:
 data={'spec':platform.system()+' '+platform.release()+' / '+platform.python_version()+' / '+os.environ.get('PROCESSOR_IDENTIFIER','')}
 for key,n,b in [('evaluate',10,{'n':[0,1,1,6],'theta':.82}),('solve',3,{'player_n':[0,1,1,6],'player_theta':.82})]:
  times=[]
  for j in range(n+1):
   c=HTTPConnection(*s.server_address,timeout=40)
   a=time.perf_counter()
   c.request('POST','/api/'+key,json.dumps(dict(b,risk_mode='expected',seed=42)),{'Content-Type':'application/json'})
   response=c.getresponse()
   v=json.loads(response.read())
   ms=round((time.perf_counter()-a)*1000,1);c.close()
   assert response.status==200
   if j:times.append(ms)
  data[key]=[min(times),statistics.median(times),max(times)]
  if key=='solve':
   print(v['objective_value'],v['comparison']);assert v['comparison']['player_score']==100
 print(data);Path('bench.json').write_text(json.dumps(data),encoding='utf8')
finally:s.shutdown();s.server_close()
