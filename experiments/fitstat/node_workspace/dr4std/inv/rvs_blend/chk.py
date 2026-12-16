import importlib,sys
for m in ['pyarrow','duckdb','polars','kinutils','veldist','numpyro','powerbin','astropy','dynamite','jax']:
    try:
        x=importlib.import_module(m); print('ok',m,getattr(x,'__file__',''),getattr(x,'__version__',''))
    except Exception as e: print('NO',m)
