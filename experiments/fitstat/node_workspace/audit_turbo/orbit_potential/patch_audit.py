"""Apply the audit instrumentation identically to a copy of orblib_f_new_mirror.f90.

1. Phase lock: SOLOUT's sampling-phase draw (rnd = ran1(1)) becomes a deterministic
   Weyl number of the dithered orbit index plus $AUDIT_PHASE_SHIFT, so legacy and
   new code sample every dither at the same phase, whatever ran1 draws (retries,
   PSF deviates) happened before it.
2. Energy log: one 'AUDIT_E orbit rtol dE/E' line per accepted integration.
Fails loudly if any anchor is missing or not unique.
"""
import sys

path = sys.argv[1]
lines = open(path).read().split("\n")


def find(anchor):
    hits = [i for i, l in enumerate(lines) if anchor in l]
    if len(hits) != 1:
        sys.exit(f"patch_audit: anchor {anchor!r} found {len(hits)} times in {path}")
    return hits[0]


i = find("real(kind=dp), private :: integrator_stepsize = 0.0_dp")
lines[i + 1:i + 1] = [
    "    real(kind=dp), public :: audit_phase_u = -1.0_dp  ! AUDIT phase lock",
    "    real(kind=dp), public :: audit_shift = -1.0_dp    ! AUDIT phase lock",
]
i = find("call computer_energy(Y, Ebeg)")
lines[i + 1:i + 1] = [
    "        block  ! AUDIT phase lock",
    "            character(len=32) :: audit_env",
    "            integer :: audit_st",
    "            if (audit_shift < 0.0_dp) then",
    "                audit_shift = 0.0_dp",
    '                call get_environment_variable("AUDIT_PHASE_SHIFT", audit_env, status=audit_st)',
    "                if (audit_st == 0) read (audit_env, *) audit_shift",
    "            end if",
    "            audit_phase_u = modulo(0.6180339887498949_dp*dble(orbit) + audit_shift, 1.0_dp)",
    "        end block",
]
i = find("rnd = ran1(1)")
ind = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
lines[i:i + 1] = [
    ind + "if (audit_phase_u >= 0.0_dp) then  ! AUDIT phase lock",
    ind + "    rnd = audit_phase_u",
    ind + "else",
    ind + "    rnd = ran1(1)",
    ind + "end if",
]
i = find("if (abs((Ebeg - Eend)/Ebeg) .lt. 0.01) then")
lines[i + 1:i + 1] = [
    "                    write (*, '(A,I9,2ES13.5)') ' AUDIT_E ', orbit, RTOL, (Ebeg - Eend)/Ebeg",
]
open(path, "w").write("\n".join(lines))
print(f"patch_audit: patched {path}")
