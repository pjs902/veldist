export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/regrid
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python - <<'EOF'
import sys; sys.path.insert(0, '/nexus/posix0/MIA-astro-env/nneum/pesmith'); import grid_env
import dynamite as dyn
c = dyn.config_reader.Configuration('config.yaml', reset_logging=True, user_logfile=False, reset_existing_output=False)
bad = []
for i in range(len(c.all_models.table)):
    m = c.all_models.get_model_from_row(i)
    assert '/veldist-fitstat/regrid/' in m.directory
    lib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=m.directory_noml, parset=m.parset)
    if not lib._orblib_marker_matches_parset(): bad.append(m.directory)
print('checked', len(c.all_models.table), 'mismatched', bad)
print('statistics', {k.name: getattr(k, 'statistic', 'diag') for k in c.system.get_unique_triaxial_visible_component().kinematic_data})
print('settings', {k: c.settings.weight_solver_settings.get(k) for k in ('pm_laplace_rowspace_kappa','pm_laplace_working_set','ridge_lambda','pm_laplace_reexpand')})
EOF
