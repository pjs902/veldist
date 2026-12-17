import sys; sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/orbit_potential"); import analyse_t1 as a, numpy as np
D=a.D
for fam in ("orblib","orblibbox"):
    A=a.load(f"{D}/turbo_s0.0_{fam}_E15", fam, 2); B=a.load(f"{D}/turbo_s0.5_{fam}_E15", fam, 2)
    for k in A:
        print(fam, k, A[k].shape, "sum per bundle", np.round(A[k].sum(1),4), "L1 phase", np.round(np.abs(A[k]-B[k]).sum(1),5), "L1 self", np.abs(A[k]-A[k]).sum())
    print(a.energy(f"{D}/turbo_s0.0_{fam}_E15", fam))
