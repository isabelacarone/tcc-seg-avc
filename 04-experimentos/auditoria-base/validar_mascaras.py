import os,sys,re,collections as C
import numpy as np
from PIL import Image
R=sys.argv[1]
def diff(g,f):
    o=np.array(Image.open(os.path.join(R,g,'OVERLAY',f)).convert('RGB')).astype(int)
    p=np.array(Image.open(os.path.join(R,g,'PNG',f)).convert('RGB')).astype(int)
    return o,p
# 1) validacao da derivacao usando External_Test (tem MASKS e OVERLAY)
ds=[];emp=C.Counter();g='External_Test'
for f in sorted(os.listdir(os.path.join(R,g,'MASKS'))):
    o,p=diff(g,f);m=np.array(Image.open(os.path.join(R,g,'MASKS',f)).convert('L'))>0
    d=np.abs(o-p).sum(2)>0
    if m.sum()==0 and d.sum()==0: emp['ambas vazias']+=1;continue
    if m.sum()==0 or d.sum()==0: emp['so uma vazia']+=1;ds.append(0.0);continue
    ds.append(2*(m&d).sum()/(m.sum()+d.sum()))
ds=np.array(ds);print('External: Dice MASK vs (OVERLAY-PNG): n',len(ds),'med',np.median(ds),'min',ds.min(),'p5',np.percentile(ds,5),emp)
# 2) cor e area em todas as sobreposicoes
for g in ['Ischemia','Bleeding','External_Test']:
    fs=sorted(os.listdir(os.path.join(R,g,'OVERLAY')));st=C.Counter();fr=[];nv=C.Counter();bad=[]
    for f in fs:
        o,p=diff(g,f);d=o-p;mk=np.abs(d).sum(2)>0;a=mk.mean();fr.append(a)
        if not mk.any(): st['vazio']+=1;continue
        s=np.sign(d[mk]).astype(int);red=((s[:,0]>=0)&(s[:,1]<=0)&(s[:,2]<=0)).mean()
        # cor do overlay nos pixels alterados
        mean=o[mk].mean(0).round().astype(int)
        hue='R' if mean[0]>mean[1]+40 and mean[0]>mean[2]+40 else ('RB' if mean[0]>mean[1]+40 and mean[2]>mean[1]+40 else 'outro')
        st[hue]+=1
        if a>0.25 or hue=='outro': bad.append((f,round(float(a),3),hue))
    fr=np.array(fr);print(g,len(fs),dict(st),'area med',round(float(np.median(fr)),4),'max',round(float(fr.max()),3),'suspeitos',len(bad),bad[:8])
