
import yaml,sys
c=yaml.safe_load(open(sys.argv[1]))
st=c['system_components']['stars']
k=st.get('kinematics',{})
for n,v in k.items(): print(n, {kk:vv for kk,vv in v.items() if kk not in ('weight',)})
