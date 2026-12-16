
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',200)
r=pd.read_csv('rvs_in.csv'); m=pd.read_csv('muse_all.csv'); a=pd.read_csv('apogee_n5139.csv')

x=pd.read_csv('id_match.csv'); print(x[['source_id','R','radial_velocity','RVel_r','RVel_m','e_RVel_r','e_RVel_m','hq','keep']].to_string())
