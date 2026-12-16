import pandas as pd, numpy as np, pyarrow.parquet as pq, sys
pd.set_option('display.width',250); pd.set_option('display.max_columns',60); pd.set_option('display.max_rows',300)
N='/nexus/posix0/MIA-astro-env/nneum/pesmith'
f=N+'/dr4_gc/data/NGC_5139/all_source_rvs_cone.parquet'
sch=pq.read_schema(f); print(len(sch.names),'cols'); print(sch.names)
a=pq.read_table(f).to_pandas(); print(len(a))
r=pd.read_csv(N+'/veldist-fitstat/dr4std/inv/rvs/rvs_in.csv')
r['gg']=r.phot_g_mean_mag-r.grvs; b=r[np.isfinite(r.bp_rp)&(r.R>8)]
co=np.polyfit(b.bp_rp,b.gg,2); r['exc']=r.gg-np.polyval(co,r.bp_rp.fillna(r.bp_rp.median()))
m=r.merge(a,on='source_id',how='left',suffixes=('','_a')); print('merged',len(m),'with rvs row',m[a.columns[1] if a.columns[0]=='source_id' else a.columns[0]].notna().sum())
k=m[m.keep]
print('--- columns with blend/crowd/deblend/transit/contam names')
cand=[c for c in a.columns if any(s in c.lower() for s in ['blend','crowd','contam','transit','nb_','n_','flag','ruwe','rv_'])]
print(cand)
num=[c for c in a.columns if c!='source_id' and pd.api.types.is_numeric_dtype(a[c])]
rows=[]
for c in num:
    x=k[c].astype(float); ok=np.isfinite(x)
    if ok.sum()<50 or x[ok].nunique()<2: continue
    rows.append((c,ok.sum(),x[ok].nunique(),round(x[ok].min(),3),round(x[ok].max(),3),round(pd.Series(x[ok]).corr(k.exc[ok],method='spearman'),3)))
print(pd.DataFrame(rows,columns=['col','n','nuniq','min','max','spearman_vs_exc']).sort_values('spearman_vs_exc',key=abs,ascending=False).to_string(index=False))

k=k.copy(); k['fdb']=k.rv_nb_deblended_transits/k.rv_nb_transits
print('rv_nb_deblended_transits value counts (keep):'); print(k.rv_nb_deblended_transits.value_counts().sort_index().head(15).to_string())
print('rv_nb_transits describe'); print(k.rv_nb_transits.describe().round(2).to_string())
print('fdb quantiles',k.fdb.quantile([.1,.25,.5,.75,.9,.99]).round(3).tolist(),' spearman fdb vs exc',round(k.fdb.corr(k.exc,method='spearman'),3))
print('frac with any deblended transit:',(k.rv_nb_deblended_transits>0).mean().round(3),' exc>0.6:',(k.exc>0.6).mean().round(3),' exc>0.4:',(k.exc>0.4).mean().round(3))
print('crosstab exc>0.6 vs ndb>0'); print(pd.crosstab(k.exc>0.6,k.rv_nb_deblended_transits>0).to_string())
print('crosstab exc>0.4 vs ndb>0'); print(pd.crosstab(k.exc>0.4,k.rv_nb_deblended_transits>0).to_string())
print('median exc by ndb bin'); print(k.groupby(pd.cut(k.rv_nb_deblended_transits,[-1,0,1,2,4,8,100]))['exc'].agg(['count','median']).round(2).to_string())
print('median exc by fdb bin'); print(k.groupby(pd.cut(k.fdb,[-.01,0,.1,.25,.5,.75,1.0]))['exc'].agg(['count','median']).round(2).to_string())
# APOGEE test
rmad=lambda x:1.4826*np.median(np.abs(x-np.median(x)))
a2=pd.read_csv(N+'/veldist-fitstat/dr4std/inv/rvs/apogee_n5139.csv'); ap=a2[np.isfinite(a2.VHELIO_AVG)&(a2.VERR>0)&((a2.NVISITS<2)|(a2.VSCATTER<1))]
x=k.merge(ap,left_on='source_id',right_on='GAIAEDR3_SOURCE_ID'); x['dv']=x.radial_velocity-x.VHELIO_AVG
print('APOGEE-matched n',len(x))
def rep(nm,m):
    s=x[m]
    if len(s)>3: print('%-28s n %4d rsd %.2f frac|dv|>10 %.2f'%(nm,len(s),rmad(s.dv),(s.dv.abs()>10).mean()))
rep('all',x.exc>-99); rep('exc<0.4',x.exc<0.4); rep('exc<0.6',x.exc<0.6); rep('exc>=0.6',x.exc>=0.6); rep('exc>=0.4',x.exc>=0.4)
rep('ndb==0',x.rv_nb_deblended_transits==0); rep('ndb>0',x.rv_nb_deblended_transits>0); rep('fdb<0.25',x.fdb<0.25); rep('fdb>=0.5',x.fdb>=0.5)
rep('ndb==0 & exc<0.6',(x.rv_nb_deblended_transits==0)&(x.exc<0.6)); rep('ndb==0 & exc>=0.6',(x.rv_nb_deblended_transits==0)&(x.exc>=0.6)); rep('ndb>0 & exc<0.6',(x.rv_nb_deblended_transits>0)&(x.exc<0.6))
for c in ['rv_expected_sig_to_noise','rv_renormalised_gof','rv_single_outlier_probability','rv_chisq_pvalue','rv_amplitude_robust','rv_uwe_robust','fraction_double_lined']:
    if c in x: 
        q=x[c].astype(float); print(c,'spearman |dv|:',round(q.corr(x.dv.abs(),method='spearman'),3),'  vs exc:',round(q.corr(x.exc,method='spearman'),3))
print('fdb spearman |dv|',round(x.fdb.corr(x.dv.abs(),method='spearman'),3),' exc spearman |dv|',round(x.exc.corr(x.dv.abs(),method='spearman'),3))

