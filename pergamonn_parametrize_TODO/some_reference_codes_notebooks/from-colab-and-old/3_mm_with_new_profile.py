#@title **OpenMM minimization with new dihedral potential optimized with genetic algorithm:**
#@markdown We are performing a minimization of the structure with the new dihedral energies parametrized.

#@markdown **Important:** Force field, force constant and convergence threshold parameters will be the same from previous OpenMM minimization.

from openmm import app, unit
from openmm.app import HBonds, NoCutoff, PDBFile
from openff.toolkit.topology import Molecule, Topology
from openff.toolkit.typing.engines.smirnoff import ForceField
from openff.toolkit.utils import get_data_file_path
from simtk.openmm.app import PDBFile

import openmm as mm
from openmm import *
from openmm.app import *
from openmm.unit import *
# import pytraj as pt
import xml.etree.ElementTree as ET
xml = openmm.XmlSerializer.serialize(system)
root = ET.fromstring(xml)

from sys import stdout, exit, stderr
import os, math, fnmatch

workDir2 = "/content/"

if os.path.exists(os.path.join(workDir2, "potential_energy_new.txt")):
  os.remove(os.path.join(workDir2,"potential_energy_new.txt"))
else:
  pass

# Create an OpenFF Molecule object for benzene from sdf
from openff.toolkit.topology import Molecule
molecule = Molecule.from_smiles(Smiles)
# molecule = Molecule.from_file("/content/mol_files/0_min.mol")

# Create an OpenMM ForceField object with AMBER ff14SB and TIP3P with compatible ions
from simtk.openmm.app import ForceField
forcefield = ForceField('amber99sb.xml')

# Register the  template generator
forcefield.registerTemplateGenerator(type_generator_options.generator)

potential_energy = []
dihe_degree = []
for deg in range(-180, (180+int(degrees_steps)), int(degrees_steps)):
  pdbfile = PDBFile(os.path.join(workDir, "mol_files/" + str(deg) + "_min.pdb"))
  system = forcefield.createSystem(pdbfile.topology, nonbondedCutoff=1*nanometer, constraints=HBonds)


  energy_expression = "k*(1-cos(periodicity*theta-theta0))"
  custom_torsion_force = CustomTorsionForce(energy_expression)
  custom_torsion_force.addGlobalParameter("k", int(Force_constant))
  custom_torsion_force.addGlobalParameter("periodicity", 1)
  custom_torsion_force.addGlobalParameter("theta0", math.radians(deg))
  custom_torsion_force.addTorsion(int(atom1), int(atom2), int(atom3), int(atom4))
  system.addForce(custom_torsion_force)

  dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
  count = 0
  for k,v in dict_params.items():
    PK_IDIVF, PHASE, PN = v
    dih.addTorsion(int(atom1), int(atom2), int(atom3), int(atom4), PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
    count += 1

  integrator = LangevinIntegrator(300*kelvin, 1/picosecond, 0.002*picoseconds)
  simulation = Simulation(pdbfile.topology, system, integrator)
  simulation.context.setPositions(pdbfile.positions)

  dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
  for i in range(dih.getNumTorsions()):
    particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
    if particle2 == int(atom2) and particle3 == int(atom3):
      dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 1, 0, 0)
      dih.updateParametersInContext(simulation.context)
    elif particle2 == int(atom3) and particle3 == int(atom2):
      dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 1, 0, 0)
      dih.updateParametersInContext(simulation.context)

  dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
  a = (dih.getNumTorsions() - 1) - count
  b = 0
  for k,v in dict_params.items():
    PK_IDIVF, PHASE, PN = v
    b += 1
    dih.setTorsionParameters(a+b, particle1, particle2, particle3, particle4, PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
    dih.updateParametersInContext(simulation.context)

  dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
  for i in range(dih.getNumTorsions()):
    particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
    # if particle2 == int(atom2) and particle3 == int(atom3):
    #   print(dih.getTorsionParameters(i))

  simulation.minimizeEnergy(tolerance=float(opt_tol)*kilojoule/mole, maxIterations=int(10000))
  minpositions = simulation.context.getState(getPositions=True).getPositions()
  app.PDBFile.writeFile(pdbfile.topology, minpositions, open(os.path.join(workDir2, "pdb_min/" + str(deg) + '_min_new.pdb'), 'w'))

  energy_kcal =  (simulation.context.getState(getEnergy=True).getPotentialEnergy())
  potential_energy.append(energy_kcal)
  dihe_degree.append(deg)
  for i, f in enumerate(system.getForces()):
    state = simulation.context.getState(getEnergy=True, groups={i})
    # print(f.getName(), state.getPotentialEnergy())

  # print(str(deg) + " =", str(energy_kcal))
  print("Running minimization for step:" + str(deg))
  print(str(energy_kcal), file=open("potential_energy_new.txt", "a",))

#Prepare the relative energy from MM with new dihedral potential
import pandas as pd
dataset = pd.read_csv('/content/potential_energy_new.txt', delimiter = " ", header=None)
df = pd.DataFrame(dataset)
df = df[df.columns[:1]]
new = df.to_numpy()
energy_new = (np.array(new) - min(new)) * 0.239006

print("Degrees    Energy")
energy_mm_new = np.round(energy_new, 4)
a_file = open("mm_new.dat", "w")
for deg, row in zip(dihe_degree, energy_new):
    degree_str = str("{:.3f}".format(deg))
    energy_new_str = str("{:.3f}".format(row[0]))
    string = degree_str.rjust(8, " ") + energy_new_str.rjust(8, " ") + " kcal/mol"
    print(string)
    np.savetxt(a_file, row, fmt='%.6f')
a_file.close()


