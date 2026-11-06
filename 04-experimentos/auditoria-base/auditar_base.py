import os,hashlib,json,collections as C,csv,sys
import numpy as np, pydicom
from PIL import Image
R=sys.argv[1]
G=['Normal','Ischemia','Bleeding','External_Test']
tags=['Rows','Columns','BitsStored','BitsAllocated','PixelRepresentation','PhotometricInterpretation','RescaleSlope','RescaleIntercept','RescaleType','PixelSpacing','SliceThickness','Modality','Manufacturer','WindowCenter','WindowWidth','PixelPaddingValue','SamplesPerPixel']
pres=['PatientID','PatientName','PatientBirthDate','PatientSex','PatientAge','StudyInstanceUID','SeriesInstanceUID','SOPInstanceUID','AccessionNumber','StudyDate','InstitutionName','ImagePositionPatient','ImageOrientationPatient','SliceLocation','InstanceNumber','PixelSpacing','RescaleSlope','RescaleIntercept']
rep={};hash_all=C.defaultdict(list);ids={};uids=C.defaultdict(lambda:C.defaultdict(set))
for g in G:
    d=os.path.join(R,g,'DICOM');c=C.defaultdict(C.Counter);p=C.Counter();err=[];hu=[]
    fs=sorted(os.listdir(d));ids[g]=set(os.path.splitext(f)[0] for f in fs)
    for f in fs:
        try:
            ds=pydicom.dcmread(os.path.join(d,f))
            for t in tags:
                v=ds.get(t,None)
                c[t][str(v) if t not in('PixelSpacing',) else ('ausente' if v is None else 'x'.join(str(round(float(a),3)) for a in v))]+=1
            for t in pres:
                v=ds.get(t,None)
                if v not in (None,''): p[t]+=1
            for t in ('PatientID','StudyInstanceUID','SeriesInstanceUID'):
                v=ds.get(t,None)
                if v not in (None,''): uids[t][str(v)].add(g+'/'+f)
            hash_all[hashlib.md5(ds.PixelData).hexdigest()].append(g+'/'+f)
        except Exception as e: err.append((f,repr(e)[:80]))
    out={t:dict(c[t].most_common(6)) for t in tags}
    for t in tags: out[t]['_distintos']=len(c[t])
    rep[g]={'n':len(fs),'erros':err[:5],'nerros':len(err),'presenca':dict(p),'tags':out}
print(json.dumps(rep,ensure_ascii=False,indent=0))
print('== IDs sobrepostos entre grupos')
for a in G:
    for b in G:
        if a<b: print(a,b,len(ids[a]&ids[b]))
for t in uids:
    print(t,'distintos',len(uids[t]),'max imagens por valor',max(len(v) for v in uids[t].values()),'valores em >1 grupo',sum(1 for v in uids[t].values() if len({x.split('/')[0] for x in v})>1))
dup=[v for v in hash_all.values() if len(v)>1]
print('== duplicatas exatas PixelData: grupos',len(dup),'imagens',sum(len(v) for v in dup),'entre pastas',sum(1 for v in dup if len({x.split('/')[0] for x in v})>1));print(dup[:5])
print('== labels');r=list(csv.DictReader(open(os.path.join(R,'External_Test','labels.csv'))));print(len(r),C.Counter(x['Stroke'] for x in r),'ids fora',len({x['image_id'] for x in r}-ids['External_Test']),len(ids['External_Test']-{x['image_id'] for x in r}))
lab={x['image_id']:x['Stroke'] for x in r}
print('== mascaras External');mc=C.Counter();sh=C.Counter();pos=C.Counter()
md=os.path.join(R,'External_Test','MASKS')
for f in sorted(os.listdir(md)):
    a=np.array(Image.open(os.path.join(md,f)));sh[(a.shape,Image.open(os.path.join(md,f)).mode)]+=1
    u=tuple(np.unique(a).tolist());mc[u]+=1;pos[(lab.get(f[:-4]),u)]+=1
print(sh);print(mc.most_common(10));print(pos.most_common(15))
print('== overlay vs png (amostra 200 por grupo)')
for g in ['Ischemia','Bleeding','External_Test']:
    fs=sorted(os.listdir(os.path.join(R,g,'OVERLAY')));res=C.Counter();ch=[];cols=C.Counter();iguais=set(fs)==set(os.listdir(os.path.join(R,g,'PNG')))
    for f in fs[:200]:
        o=np.array(Image.open(os.path.join(R,g,'OVERLAY',f)).convert('RGB')).astype(int);pz=Image.open(os.path.join(R,g,'PNG',f));res[(pz.mode,pz.size,o.shape)]+=1
        p=np.array(pz.convert('RGB')).astype(int)
        if o.shape!=p.shape: continue
        dd=np.abs(o-p).sum(2)>0;ch.append(dd.mean())
        if dd.any():
            dc=o[dd]-p[dd];cols[tuple(np.sign(dc.mean(0)).astype(int).tolist())]+=1
    print(g,'mesmos nomes PNG',iguais,res.most_common(3),'fração px alterados med',float(np.median(ch)),'zeros',sum(1 for z in ch if z==0),'de',len(ch),cols.most_common(4))
