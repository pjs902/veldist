# Server-scale production grid run. Meant to be moved to a server and run
# there (not on the laptop -- orblib_settings in NGC5139_config_production.yaml
# is well beyond laptop-scale). Copy this script + the config +
# NGC5139_production_input/ to the server and launch via
# run_production_cluster.sh, which sets the thread limits that have to be in
# the environment before numpy is imported.
#
# Resuming is the DEFAULT. This script used to call remove_all_existing_output()
# unconditionally, which on a requeued or restarted batch job would discard a
# part-finished grid and start the 500-model search again from nothing. Wiping
# now needs --fresh, said out loud.
import argparse

import dynamite as dyn

p = argparse.ArgumentParser()
p.add_argument('config', nargs='?', default='NGC5139_config_production.yaml')
p.add_argument('--fresh', action='store_true',
               help='delete all existing output first and start over')
args = p.parse_args()

print("DYNAMITE")
print("    version", dyn.__version__)
print("    installed at ", dyn.__path__)

c = dyn.config_reader.Configuration(args.config, reset_logging=True)

stars = c.system.cmp_list[-1]
print("kinematic sets: "
      f"{[(k.name, type(k).__name__) for k in stars.kinematic_data]}")

mp = c.settings.multiprocessing_settings
chunks = 'auto' if mp.get('orblib_chunks_auto') else mp['orblib_chunks']
print(f"ncpus={mp['ncpus']} total_cores={mp['total_cores']} "
      f"orblib_chunks={chunks} ncpus_weights={mp['ncpus_weights']}")
print(f"weight solver: {c.settings.weight_solver_settings['nnls_solver']}")

n_existing = len(c.all_models.table)
if args.fresh:
    print(f"--fresh: discarding {n_existing} existing model(s)")
    c.remove_all_existing_output()
elif n_existing:
    n_done = int(sum(c.all_models.table['all_done']))
    print(f"resuming: {n_existing} model(s) in the table, {n_done} finished")
else:
    print("starting a new grid")

stop = c.settings.parameter_space_settings['stopping_criteria']
print(f"n_max_mods={stop['n_max_mods']} n_max_iter={stop['n_max_iter']}")
print("Grid search running (ModelIterator drives the full GridWalk loop "
      "on construction)...", flush=True)
dyn.model_iterator.ModelIterator(config=c, plots=False)

print("PRODUCTION GRID DONE")
print(f"models table: {len(c.all_models.table)} rows, "
      f"{int(sum(c.all_models.table['all_done']))} finished")
