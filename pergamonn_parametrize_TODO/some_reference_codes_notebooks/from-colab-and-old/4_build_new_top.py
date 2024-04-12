#@title **Building the new topology**:

#@markdown Select the program of your choice:

program = "All" #@param ["All", "AMBER", "GROMACS", "OpenMM"]

from openff.toolkit.topology import Molecule, Topology
import parmed

topology = pdbfile.topology
# Create the Open Forcefield Topology.

omm_system = forcefield.createSystem(pdbfile.topology)
integrator = LangevinIntegrator(300*kelvin, 1/picosecond, 0.002*picoseconds)

# Convert OpenMM System to a ParmEd structure.

dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
count = 0
for k,v in dict_params.items():
  PK_IDIVF, PHASE, PN = v
  dih.addTorsion(int(atom1), int(atom2), int(atom3), int(atom4), PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
  count = count + 1

simulation = Simulation(pdbfile.topology, omm_system, integrator)
simulation.context.setPositions(pdbfile.positions)

dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
for i in range(dih.getNumTorsions()):
  particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
  if particle2 == int(atom2) and particle3 == int(atom3):
    dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 0, 0, 0)
    dih.updateParametersInContext(simulation.context)
  elif particle2 == int(atom3) and particle3 == int(atom2):
    dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 0, 0, 0)
    dih.updateParametersInContext(simulation.context)

dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
a = (dih.getNumTorsions() - 1) - count
b = 0
for k,v in dict_params.items():
  PK_IDIVF, PHASE, PN = v
  b = b + 1
  dih.setTorsionParameters(a+b, particle1, particle2, particle3, particle4, PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
  dih.updateParametersInContext(simulation.context)

parmed_structure = parmed.openmm.load_topology(pdbfile.topology, omm_system, pdbfile.positions)

if program == "AMBER":

  parmed_structure.save('system_amber.prmtop', overwrite=True)
  parmed_structure.save('system_amber.inpcrd', overwrite=True)
  parmed_structure.save('system_amber.pdb', overwrite=True)
  parmed_structure.save('system_amber.mol2', overwrite=True)

  amber_top = os.path.exists('system_amber.prmtop')
  amber_crd = os.path.exists('system_amber.inpcrd')
  amber_pdb = os.path.exists('system_amber.pdb')
  if amber_top == True and amber_crd == True and amber_pdb == True:
    print("Successfully generated topology! :-)")
  else:
    print("ERROR: Check your inputs! ")

elif program == "GROMACS":

  parmed_structure.save('system_gromacs.top', overwrite=True)
  parmed_structure.save('system_gromacs.gro', overwrite=True)
  parmed_structure.save('system_gromacs.pdb', overwrite=True)
  gromacs_top = os.path.exists('system_gromacs.top')
  gromacs_gro = os.path.exists('system_gromacs.gro')
  gromacs_pdb = os.path.exists('system_gromacs.pdb')
  if gromacs_top == True and gromacs_gro == True and gromacs_pdb == True:
    print("Successfully generated topology! :-)")
  else:
    print("ERROR: Check your inputs! ")

elif program == "OpenMM":

  parmed_structure.save('system_openMM.pdb', overwrite=True)
  with open('system_openMM.xml', 'w') as output:
    output.write(XmlSerializer.serialize(omm_system))
  openmm_pdb = os.path.exists('system_openMM.pdb')
  openmm_xml = os.path.exists('system_openMM.xml')
  if openmm_pdb == True and openmm_xml == True:
    print("Successfully generated topology! :-)")
  else:
    print("ERROR: Check your inputs! ")

else:

  parmed_structure.save('system_amber.prmtop', overwrite=True)
  parmed_structure.save('system_amber.inpcrd', overwrite=True)
  parmed_structure.save('system_amber.pdb', overwrite=True)

  parmed_structure.save('system_gromacs.top', overwrite=True)
  parmed_structure.save('system_gromacs.gro', overwrite=True)
  parmed_structure.save('system_gromacs.pdb', overwrite=True)

  parmed_structure.save('system_openMM.pdb', overwrite=True)
  with open('system_openMM.xml', 'w') as output:
    output.write(XmlSerializer.serialize(omm_system))

  amber_top = os.path.exists('system_amber.prmtop')
  amber_crd = os.path.exists('system_amber.inpcrd')
  amber_pdb = os.path.exists('system_amber.pdb')
  gromacs_top = os.path.exists('system_gromacs.top')
  gromacs_gro = os.path.exists('system_gromacs.gro')
  gromacs_pdb = os.path.exists('system_gromacs.pdb')
  openmm_pdb = os.path.exists('system_openMM.pdb')
  openmm_xml = os.path.exists('system_openMM.xml')
  if amber_top == True and amber_crd == True and amber_pdb == True and gromacs_top == True and gromacs_gro == True and gromacs_pdb == True and openmm_pdb == True and openmm_xml == True:
    print("Successfully generated topology! :-)")
  else:
    print("ERROR: Check your inputs! ")


