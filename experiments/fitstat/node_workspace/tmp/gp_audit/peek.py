
import yaml,sys
c=yaml.safe_load(open(sys.argv[1]))
def walk(d,path=''):
    if isinstance(d,dict):
        for k,v in d.items():
            if k=='parameters':
                for pn,pv in v.items(): print(path, pn, {kk:pv.get(kk) for kk in ('fixed','value','logarithmic','par_generator_settings')})
            else: walk(v,path+'/'+str(k))
walk(c['system_components'])
print(c.get('reuse_orblib_across_ml'), [ (k,v) for k,v in c.items() if 'reuse' in str(k)])
ps=c.get('parameter_space_settings',{}); print({k:v for k,v in ps.items() if k!='generator_settings'})
