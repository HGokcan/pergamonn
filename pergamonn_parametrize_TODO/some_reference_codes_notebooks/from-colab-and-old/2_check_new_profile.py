#@title **Check the new profile optimized**:

#@markdown  The values that are printed in the previous cell, are the values that we should add to the force field to have a correct parametrization of the dihedral.

#@markdown  Select how many functions do you want to add to your topology:

PK_IDIVF1 = fitted_coefficients_list[0]
PK_IDIVF2 = fitted_coefficients_list[1:3]
PK_IDIVF3 = fitted_coefficients_list[3:6]
PK_IDIVF4 = fitted_coefficients_list[6:10]
PK_IDIVF5 = fitted_coefficients_list[10:15]
PK_IDIVF6 = fitted_coefficients_list[15:21]
PK_IDIVF7 = fitted_coefficients_list[21:28]

PHASE1 = phase_offset_list[0]
PHASE2 = phase_offset_list[1:3]
PHASE3 = phase_offset_list[3:6]
PHASE4 = phase_offset_list[6:10]
PHASE5 = phase_offset_list[10:15]
PHASE6 = phase_offset_list[15:21]
PHASE7 = phase_offset_list[21:28]

PN1 = multiplicity_list[0]
PN2 = multiplicity_list[1:3]
PN3 = multiplicity_list[3:6]
PN4 = multiplicity_list[6:10]
PN5 = multiplicity_list[10:15]
PN6 = multiplicity_list[15:21]
PN7 = multiplicity_list[21:28]

functions = "5" #@param ["1", "2", "3", "4", "5", "6", "7"]

mm_file = "mm.dat"
mm = list(map(float, open(mm_file).read().split()))
angles = range(-180, (180 + int(degrees_steps)), int(degrees_steps))
values = []

if functions == "1":
    dict_params = {0: [PK_IDIVF1, PHASE1, PN1]}
    for i, ANGLE in enumerate(angles):
        EDIHEDRAL1 = PK_IDIVF1 * (1 + math.cos(math.radians(PN1 * ANGLE - PHASE1)))
        values.append(EDIHEDRAL1 + mm[i])

elif functions == "2":
    dict_params = {1: [PK_IDIVF2[1], PHASE2[1], PN2[1]]}
    for i, ANGLE in enumerate(angles):
        EDIHEDRAL2 = PK_IDIVF2[1] * (1 + math.cos(math.radians(PN2[1] * ANGLE - PHASE2[1])))
        values.append(EDIHEDRAL2 + mm[i])

elif functions == "3":
    dict_params = {1: [PK_IDIVF3[1], PHASE3[1], PN3[1]], 2: [PK_IDIVF3[2], PHASE3[2], PN3[2]]}
    for i, ANGLE in enumerate(angles):
        EDIHEDRAL2 = PK_IDIVF3[1] * (1 + math.cos(math.radians(PN3[1] * ANGLE - PHASE3[1])))
        EDIHEDRAL3 = PK_IDIVF3[2] * (1 + math.cos(math.radians(PN3[2] * ANGLE - PHASE3[2])))
        values.append(EDIHEDRAL2 + EDIHEDRAL3 + mm[i])

elif functions == "4":
    dict_params = {1: [PK_IDIVF4[1], PHASE4[1], PN4[1]], 2: [PK_IDIVF4[2], PHASE4[2], PN4[2]], 3: [PK_IDIVF4[3], PHASE4[3], PN4[3]]}
    for i, ANGLE in enumerate(angles):
        EDIHEDRAL2 = PK_IDIVF4[1] * (1 + math.cos(math.radians(PN4[1] * ANGLE - PHASE4[1])))
        EDIHEDRAL3 = PK_IDIVF4[2] * (1 + math.cos(math.radians(PN4[2] * ANGLE - PHASE4[2])))
        EDIHEDRAL4 = PK_IDIVF4[3] * (1 + math.cos(math.radians(PN4[3] * ANGLE - PHASE4[3])))
        values.append(EDIHEDRAL2 + EDIHEDRAL3 + EDIHEDRAL4 + mm[i])

elif functions == "5":
    dict_params = {1: [PK_IDIVF5[1], PHASE5[1], PN5[1]], 2: [PK_IDIVF5[2], PHASE5[2], PN5[2]], 3: [PK_IDIVF5[3], PHASE5[3], PN5[3]], 4: [PK_IDIVF5[4], PHASE5[4], PN5[4]]}
    for i, ANGLE in enumerate(angles):
        EDIHEDRAL2 = PK_IDIVF5[1] * (1 + math.cos(math.radians(PN5[1] * ANGLE - PHASE5[1])))
        EDIHEDRAL3 = PK_IDIVF5[2] * (1 + math.cos(math.radians(PN5[2] * ANGLE - PHASE5[2])))
        EDIHEDRAL4 = PK_IDIVF5[3] * (1 + math.cos(math.radians(PN5[3] * ANGLE - PHASE5[3])))
        EDIHEDRAL5 = PK_IDIVF5[4] * (1 + math.cos(math.radians(PN5[4] * ANGLE - PHASE5[4])))
        values.append(EDIHEDRAL2 + EDIHEDRAL3 + EDIHEDRAL4 + EDIHEDRAL5 + mm[i])

elif functions == "6":
    dict_params = {1: [PK_IDIVF6[1], PHASE6[1], PN6[1]], 2: [PK_IDIVF6[2], PHASE6[2], PN6[2]], 3: [PK_IDIVF6[3], PHASE6[3], PN6[3]], 4: [PK_IDIVF6[4], PHASE6[4], PN6[4]], 5: [PK_IDIVF6[5], PHASE6[5], PN6[5]]}
    for i, ANGLE in enumerate(angles):
        EDIHEDRAL2 = PK_IDIVF6[1] * (1 + math.cos(math.radians(PN6[1] * ANGLE - PHASE6[1])))
        EDIHEDRAL3 = PK_IDIVF6[2] * (1 + math.cos(math.radians(PN6[2] * ANGLE - PHASE6[2])))
        EDIHEDRAL4 = PK_IDIVF6[3] * (1 + math.cos(math.radians(PN6[3] * ANGLE - PHASE6[3])))
        EDIHEDRAL5 = PK_IDIVF6[4] * (1 + math.cos(math.radians(PN6[4] * ANGLE - PHASE6[4])))
        EDIHEDRAL6 = PK_IDIVF6[5] * (1 + math.cos(math.radians(PN6[5] * ANGLE - PHASE6[5])))
        values.append(EDIHEDRAL2 + EDIHEDRAL3 + EDIHEDRAL4 + EDIHEDRAL5 + EDIHEDRAL6 + mm[i])

elif functions == "7":
    dict_params = {1: [PK_IDIVF7[1], PHASE7[1], PN7[1]], 2: [PK_IDIVF7[2], PHASE7[2], PN7[2]], 3: [PK_IDIVF7[3], PHASE7[3], PN7[3]], 4: [PK_IDIVF7[4], PHASE7[4], PN7[4]], 5: [PK_IDIVF7[5], PHASE7[5], PN7[5]], 6: [PK_IDIVF7[6], PHASE7[6], PN7[6]]}
    for i, ANGLE in enumerate(angles):
        EDIHEDRAL2 = PK_IDIVF7[1] * (1 + math.cos(math.radians(PN7[1] * ANGLE - PHASE7[1])))
        EDIHEDRAL3 = PK_IDIVF7[2] * (1 + math.cos(math.radians(PN7[2] * ANGLE - PHASE7[2])))
        EDIHEDRAL4 = PK_IDIVF7[3] * (1 + math.cos(math.radians(PN7[3] * ANGLE - PHASE7[3])))
        EDIHEDRAL5 = PK_IDIVF7[4] * (1 + math.cos(math.radians(PN7[4] * ANGLE - PHASE7[4])))
        EDIHEDRAL6 = PK_IDIVF7[5] * (1 + math.cos(math.radians(PN7[5] * ANGLE - PHASE7[5])))
        EDIHEDRAL7 = PK_IDIVF7[6] * (1 + math.cos(math.radians(PN7[6] * ANGLE - PHASE7[6])))
        values.append(EDIHEDRAL2 + EDIHEDRAL3 + EDIHEDRAL4 + EDIHEDRAL5 + EDIHEDRAL6 + EDIHEDRAL7+ mm[i])

values = np.array(values)
values = values - min(values)

#Plot AIMNet2, MM and the new dihedral potential
%matplotlib inline
import matplotlib.pyplot as plt
plt.style.use('seaborn-whitegrid')

plt.plot(dihe_degree, aimnet_energies, linewidth = 1.5, label = model_name)
plt.plot(dihe_degree, energy_diff, linewidth = 1.5, label = Force_field)
plt.plot(dihe_degree, values, linewidth = 1.5, label = "Optimized values")
plt.xticks(np.arange(min(dihe_degree), max(dihe_degree)+1, 60.0))
plt.xlim([-180, 180])
plt.legend(frameon=True)
plt.xlabel('Dihedral Angle Degree')
plt.ylabel('Relative energy (kcal/mol)')
plt.savefig("aimnet2_mm_fit.png", dpi=600, bbox_inches='tight')

