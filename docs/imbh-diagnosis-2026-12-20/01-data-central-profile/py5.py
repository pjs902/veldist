
import numpy as np, pandas as pd, pyarrow.parquet as pq, json
P='/Users/pesmith/research/omegaCen/dynamite_dataprep/merged.parquet'
names=pq.ParquetFile(P).schema.names
sel=[c for c in names if c.startswith('selection') or c in ('ID','RA','DEC','pmra_corrected','pmdec_corrected','x','y','mag_F625W','F625W','F814W')]

df=pd.read_parquet(P,columns=[c for c in sel])
FAST=dict(A=532867,B=475236,C=1422379,D=476492,E=509644,F=476467,G=510061)
idc='ID' if 'ID' in df else df.columns[0]
sub=df[df[idc].isin(list(FAST.values()))]

RA0,DE0=201.696833,-47.479569
dx=(df.RA-RA0)*np.cos(np.radians(DE0))*3600; dy=(df.DEC-DE0)*3600; R=np.hypot(dx,dy)
v=np.hypot(df.pmra_corrected,df.pmdec_corrected)*26.044
scols=[c for c in df.columns if c.startswith('selection')]
for a0,a1 in [(0,10),(10,30),(30,100)]:
  for v0,v1 in [(0,40),(40,60),(60,120)]:
    m=(R>=a0)&(R<a1)&(v>=v0)&(v<v1)&df.selection_hq_astrometry.eq(1)
    print(a0,a1,v0,v1,int(m.sum()), {c: round(float(df.loc[m,c].mean()),3) for c in scols})
