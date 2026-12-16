import re, sys
W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
s = open(f"{W}/prod/config.yaml").read()
outer = ""
for n in ("ziliotto", "scalco_f2f3", "bellini_f1"):
    outer += f'''            {n}_pm:
                weight: 1.0
                type: ProperMotions
                datafile: "{n}_veldist_pm_2dhist.npz"
                aperturefile: "{n}_veldist_aperture.dat"
                binfile: "{n}_veldist_bins.dat"
                relative: True
                rotation_rows:
                    datafile: "{n}_pm_rot_rows.ecsv"
                    weightfile: "{n}_pm_rot_weights.ecsv"
                    normalisation: pass0
'''
a = '                binfile: "gaia_veldist_bins.dat"\n'
assert s.count(a) == 1
s = s.replace(a, a + outer)
for k, v in (("nE", 6), ("nI2", 5), ("nI3", 4), ("dithering", 1)):
    s, n = re.subn(rf"^(    {k}:) *\d+", rf"\g<1> {v}", s, flags=re.M)
    assert n == 1, k
s = s.replace('input_directory: "input/NGC5139_perstar_xeast/"', f'input_directory: "{W}/smoke/input/"')
s = s.replace('output_directory: "NGC5139_output/"', f'output_directory: "{W}/smoke/out/"')
assert f"{W}/smoke/input/" in s and f"{W}/smoke/out/" in s
s = "# SMOKE TEST: production config + outer relative PM sets (rows, diag), tiny orbit library. Not science.\n" + s
open(f"{W}/smoke/config.yaml", "w").write(s)
print("ok")
