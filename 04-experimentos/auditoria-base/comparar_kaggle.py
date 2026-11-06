import json, os, sys, time, urllib.request, urllib.parse, collections as C
sys.stdout.reconfigure(encoding='utf8')
ROOT, OUT = sys.argv[1], sys.argv[2]
BASE = 'https://www.kaggle.com/api/v1/datasets/list/ozguraslank/brain-stroke-ct-dataset'
remote = {}; tok = None; pages = 0
while True:
    q = {'pageSize': 1000}
    if tok: q['pageToken'] = tok
    req = urllib.request.Request(BASE + '?' + urllib.parse.urlencode(q), headers={'User-Agent': 'python-urllib'})
    d = json.load(urllib.request.urlopen(req, timeout=60))
    for f in d.get('datasetFiles', []):
        remote[f['name']] = f['totalBytes']
    pages += 1
    tok = d.get('nextPageToken') or d.get('nextPageTokenNullable')
    if not tok or pages > 400: break
    time.sleep(0.4)
print('paginas', pages, 'arquivos remotos', len(remote), 'bytes', sum(remote.values()))
local = {}
base = os.path.dirname(ROOT)
for r, _, fs in os.walk(ROOT):
    for f in fs:
        p = os.path.join(r, f)
        local[os.path.relpath(p, base).replace(os.sep, '/')] = os.path.getsize(p)
print('arquivos locais', len(local), 'bytes', sum(local.values()))
so_r = sorted(set(remote) - set(local)); so_l = sorted(set(local) - set(remote))
dif = [k for k in set(remote) & set(local) if remote[k] != local[k]]
print('so no Kaggle', len(so_r), so_r[:10]); print('so local', len(so_l), so_l[:10]); print('tamanho diferente', len(dif), dif[:10])
print(C.Counter('/'.join(k.split('/')[1:3]) for k in remote).most_common())
json.dump(remote, open(OUT, 'w', encoding='utf8'))
