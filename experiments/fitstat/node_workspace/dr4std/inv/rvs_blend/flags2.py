import pandas as pd, numpy as np, pyarrow.parquet as pq
N='/nexus/posix0/MIA-astro-env/nneum/pesmith'
a=pq.read_table(N+'/dr4_gc/data/NGC_5139/all_source_rvs_cone.parquet',columns=['source_id','grvs_mag','grvs_mag_is_valid','grvs_mag_invalid_reason','grvs_mag_nb_transits','external_apparent_grvs','external_apparent_grvs_origin','rv_nb_transits','rv_nb_deblended_transits']).to_pandas()
r=pd.read_csv(N+'/veldist-fitstat/dr4std/inv/rvs/rvs_in.csv')
r['gg']=r.phot_g_mean_mag-r.grvs; b=r[np.isfinite(r.bp_rp)&(r.R>8)]
co=np.polyfit(b.bp_rp,b.gg,2); r['exc']=r.gg-np.polyval(co,r.bp_rp.fillna(r.bp_rp.median()))
k=r.merge(a,on='source_id'); k=k[k.keep].copy()
rmad=lambda x:1.4826*np.median(np.abs(x-np.median(x)))
print('grvs_mag_is_valid counts',k.grvs_mag_is_valid.value_counts().to_dict())
print('grvs==grvs_mag where valid:',np.nanmax(np.abs(k.grvs-k.grvs_mag)[k.grvs_mag_is_valid==1]).round(4),' grvs==external where invalid:',np.nanmax(np.abs(k.grvs-k.external_apparent_grvs)[k.grvs_mag_is_valid==0]).round(4) if (k.grvs_mag_is_valid==0).any() else 'n/a')
print(k.groupby('grvs_mag_is_valid').exc.describe().round(2).to_string())
print(pd.crosstab(k.exc>0.6,k.grvs_mag_is_valid).to_string()); print(pd.crosstab(k.exc>0.4,k.grvs_mag_is_valid).to_string())
print('invalid reasons',k.grvs_mag_invalid_reason.value_counts().to_dict(),'origin(ext) by valid',k.groupby('grvs_mag_is_valid').external_apparent_grvs_origin.value_counts().to_dict())
a2=pd.read_csv(N+'/veldist-fitstat/dr4std/inv/rvs/apogee_n5139.csv'); ap=a2[np.isfinite(a2.VHELIO_AVG)&(a2.VERR>0)&((a2.NVISITS<2)|(a2.VSCATTER<1))]
x=k.merge(ap,left_on='source_id',right_on='GAIAEDR3_SOURCE_ID'); x['dv']=x.radial_velocity-x.VHELIO_AVG
for nm,m in [('valid',x.grvs_mag_is_valid==1),('invalid',x.grvs_mag_is_valid==0),('valid&exc<0.6',(x.grvs_mag_is_valid==1)&(x.exc<0.6)),('valid&exc>=0.6',(x.grvs_mag_is_valid==1)&(x.exc>=0.6)),('invalid&exc<0.6',(x.grvs_mag_is_valid==0)&(x.exc<0.6)),('invalid&exc>=0.6',(x.grvs_mag_is_valid==0)&(x.exc>=0.6)),('ntr_grvs<=3',x.grvs_mag_nb_transits<=3)]:
    s=x[m]; print('%-18s n %4d rsd %.2f f10 %.2f'%(nm,len(s),rmad(s.dv) if len(s)>3 else np.nan,(s.dv.abs()>10).mean() if len(s) else np.nan))
# exc vs radius
print(k.groupby(pd.cut(k.R,[0,3,6,10,20,60])).apply(lambda s:pd.Series({'n':len(s),'f_exc>0.6':(s.exc>0.6).mean(),'f_exc>0.4':(s.exc>0.4).mean(),'f_invalidG':(s.grvs_mag_is_valid==0).mean()})).round(3).to_string())
