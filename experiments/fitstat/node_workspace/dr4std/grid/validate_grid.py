
import sys; sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith")
import os, yaml, numpy as np
import dynamite as dyn
c = dyn.config_reader.Configuration("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/config.yaml", reset_logging=True, user_logfile=False)
st = c.system.get_component_from_name('stars')
for k in st.kinematic_data:
    print(k.name, type(k).__name__, getattr(k,'n_spatial_bins', None) or len(k.data))
print('mge qobs min', np.min(st.mge_lum.data['q']), 'sigma min', np.min(st.mge_lum.data['sigma']))
gs = c.settings.parameter_space_settings['generator_settings']
ef = gs['escape_feasibility']
import importlib
cls = getattr(importlib.import_module(ef['module']), ef['class'])
e = cls(**ef['args']); e.setup(c); print('escape feasibility setup OK')
print('fast_stars exists', os.path.exists(ef['args']['fast_stars']))
