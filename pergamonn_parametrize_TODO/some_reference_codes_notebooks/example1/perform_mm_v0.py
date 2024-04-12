import warnings
warnings.filterwarnings("ignore")
from mdtraj.geometry import dihedral
from openmm import app, unit
from openmm.app import HBonds, NoCutoff, PDBFile
# Imports from the toolkit
import openff.toolkit
from openff.toolkit.topology import Molecule, Topology
from openff.toolkit.typing.engines.smirnoff import ForceField
from openff.toolkit.utils import get_data_file_path
from openff.toolkit.topology import Molecule

#from simtk.openmm.app import PDBFile
from openmm.app import PDBFile
from openmmforcefields.generators import SMIRNOFFTemplateGenerator
from openmmforcefields.generators import GAFFTemplateGenerator

import openmm as mm
from openmm import *
from openmm.app import *
from openmm.unit import *
from openff.toolkit import Molecule

from openmm.app import Modeller

from sys import stdout, exit, stderr
import os, math, fnmatch

from rdkit import Chem


#from simtk.openmm.app import ForceField
from openmm.app import ForceField

import pytraj as pt
import parmed
from mdtraj.geometry import dihedral
import xml.etree.ElementTree as ET
import glob

import numpy as np

def ff_options(force_field):
     small_ff_options = ['gaff-1.4', 'gaff-1.8', 'gaff-1.81', 'gaff-2.1', 'gaff-2.11', 'smirnoff99Frosst-1.1.0', 'smirnoff99Frosst-1.0.0', 'smirnoff99Frosst-1.0.9', 'smirnoff99Frosst-1.0.1', 
                         'smirnoff99Frosst-1.0.6', 'smirnoff99Frosst-1.0.5', 'smirnoff99Frosst-1.0.7', 'smirnoff99Frosst-1.0.8', 'smirnoff99Frosst-1.0.2', 'smirnoff99Frosst-1.0.4', 
                         'smirnoff99Frosst-1.0.3', 'openff-1.0.0-RC1', 'openff-1.0.1', 'openff-1.3.1-alpha.1', 'openff-1.0.0', 'openff-1.2.0', 'openff-2.0.0-rc.2', 'openff-2.0.0-rc.1', 
                         'openff-2.0.0', 'openff-1.1.0', 'openff-1.3.1', 'openff-1.1.1', 'openff-1.0.0-RC2', 'openff-1.3.0', 'openff-1.2.1']

     type_generator_options = ('GAFF', 'GAFF', 'GAFF', 'GAFF', 'GAFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF',
                            'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF')

     small_ff_include = ["'gaff-1.4'", "'gaff-1.8'", "'gaff-1.81'", "'gaff-2.1'", "'gaff-2.11'", "'smirnoff99Frosst-1.1.0'", "'smirnoff99Frosst-1.0.0'", "'smirnoff99Frosst-1.0.9'", "'smirnoff99Frosst-1.0.1'", 
                         "'smirnoff99Frosst-1.0.6'", "'smirnoff99Frosst-1.0.5'", "'smirnoff99Frosst-1.0.7'", "'smirnoff99Frosst-1.0.8'", "'smirnoff99Frosst-1.0.2'", "'smirnoff99Frosst-1.0.4'", 
                         "'smirnoff99Frosst-1.0.3'", "'openff-1.0.0-RC1'", "'openff-1.0.1'", "'openff-1.3.1-alpha.1'", "'openff-1.0.0'", "'openff-1.2.0'", "'openff-2.0.0-rc.2'", "'openff-2.0.0-rc.1'", 
                         "'openff-2.0.0'", "'openff-1.1.0'", "'openff-1.3.1'", "'openff-1.1.1'", "'openff-1.0.0-RC2'", "'openff-1.3.0'", "'openff-1.2.1'"]

     small_ff_id = small_ff_options.index(force_field)
     type_generator = type_generator_options[small_ff_id]
     small_ff = small_ff_include[small_ff_id]
    
     return type_generator, small_ff, type_generator_options
     
def register_lig(smiles,type_generator,small_ff):
    molecule = Molecule.from_smiles(smiles)
    # Teach OpenMM about the ligand molecule and force field
    ligand_generator = type_generator + "TemplateGenerator(forcefield=" + small_ff + ", molecules=[molecule])"
    type_generator_options = eval(ligand_generator)
    # Create an OpenMM ForceField object with AMBER ff14SB and TIP3P with compatible ions
    forcefield = ForceField('amber99sb.xml')
    # Register the  template generator
    forcefield.registerTemplateGenerator(type_generator_options.generator)
    
    return forcefield
             
def get_smiles(molfile):
    suppl=Chem.SDMolSupplier(molfile,removeHs=False)
    mol = [x for x in suppl][0] 
    smi=None
    if mol is not None:
       smi=Chem.MolToSmiles(mol)
       
    return smi   
       
class perform_mm:



  def __init__(self,molfiles=None,
                    moldir='conformers/',
                    force_field="gaff-2.11",
                    dihedral_potE="0",
                    force_const=1000,
                    opt_tol=0.001,                    
                    outdir='mm_min',
                    small_ff_options=[None,None,None],
                    registered_ff=[]):



    self.force_field=force_field
    self.dihedral_potE=dihedral_potE
    self.force_const=force_const
    self.opt_tol=opt_tol

    
    self.outdir=os.path.join(os.getcwd(),outdir)
    self.moldir=moldir
    
    
    if(molfiles is None):
       molfiles=[]
       for f in glob.glob1(self.moldir,"*.sdf"):
          if(f.split('.')[0].split('_')[-1]!='aim'):
              #print(f)
              molfiles.append(f)
    #else:           
    self.molfiles=[os.path.join(moldir,f) for f in molfiles]
   
    self.potential_energy=[]
    self.torsions=[]    

    if(small_ff_options[0] is None):
        type_generator, small_ff,type_generator_options=ff_options(self.force_field)
        small_ff_options=[type_generator, small_ff,type_generator_options]

    self.type_generator=small_ff_options[0] 
    self.small_ff=small_ff_options[1]
    self.type_generator_options=small_ff_options[2]
    

    if len(registered_ff)==0:  
       for i,molf in enumerate(self.molfiles):
           smile=get_smiles(molf)
           registered_ff.append(register_lig(smile,self.type_generator,self.small_ff))
           
    self.registered_ff=registered_ff         

  
  def run(self):
    
    #self.small_ff_options,self.type_generator_options,self.small_ff_include=self.ff_options()

    #small_ff_id = self.small_ff_options.index(self.force_field)
    #type_generator = self.type_generator_options[small_ff_id]
    #small_ff = self.small_ff_include[small_ff_id]

    # Create an OpenMM ForceField object with AMBER ff14SB and TIP3P with compatible ions
    #forcefield = ForceField('amber99sb.xml')
    
    for i,molfile in enumerate(self.molfiles):
        
        molecule=Molecule.from_file(molfile,file_format='sdf')

        # Teach OpenMM about the ligand molecule and force field
        #ligand_generator = self.type_generator + "TemplateGenerator(forcefield=" + self.small_ff + ", molecules=[molecule])"
        #type_generator_options = eval(ligand_generator)
        # Register the  template generator
        #forcefield.registerTemplateGenerator(type_generator_options.generator)
            
        molfname=molfile.split('/')[-1].split('.sdf')[0]
        
        tatoms=molfname.split('dih_')[-1].split('_deg')[0].split('_')
        datoms=[int(float(t)) for t in tatoms]      
        deg=float(molfname.split('_')[-1])
        
        
        mol_top = molecule.to_topology()
        modeller = Modeller(mol_top.to_openmm(), mol_top.get_positions().to_openmm())


        #system = forcefield.createSystem(modeller.topology, 
        #                                 nonbondedCutoff=1*nanometer, 
        #                                 constraints=HBonds)
        system = self.registered_ff[i].createSystem(modeller.topology, 
                                         nonbondedCutoff=1*nanometer, 
                                         constraints=HBonds)
        

        for i, f in enumerate(system.getForces()):
           f.setForceGroup(i)


        energy_expression = "k*(1-cos(periodicity*theta-theta0))"
        custom_torsion_force = CustomTorsionForce(energy_expression)
        custom_torsion_force.addGlobalParameter("k", int(self.force_const))
        custom_torsion_force.addGlobalParameter("periodicity", 1)
        custom_torsion_force.addGlobalParameter("theta0", math.radians(deg))

        custom_torsion_force.addTorsion(int(datoms[0]), int(datoms[1]), int(datoms[2]), int(datoms[3]))
        
        system.addForce(custom_torsion_force)

        integrator = LangevinIntegrator(300*kelvin, 1/picosecond, 0.002*picoseconds)
        simulation = Simulation(modeller.topology, system, integrator)
        simulation.context.setPositions(modeller.positions)

        if self.dihedral_potE == "0":
        
          dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
          for i in range(dih.getNumTorsions()):
            particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
            if particle2 == int(datoms[1]) and particle3 == int(datoms[2]):            
              dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 1, 0, 0)
              dih.updateParametersInContext(simulation.context)

            elif particle2 == int(datoms[2]) and particle3 == int(datoms[1]):            
              dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 1, 0, 0)
              dih.updateParametersInContext(simulation.context)
              
            else:
              pass
        else:
          pass

        print('Running MM minimization torsion=[%d,%d,%d,%d] dih=%.2f'%(datoms[0],datoms[1],datoms[2],datoms[3],deg))
        simulation.minimizeEnergy(tolerance=float(self.opt_tol)*kilojoule/mole, maxIterations=int(1000000))
        energy_kcal =  (simulation.context.getState(getEnergy=True).getPotentialEnergy())

        #mmener_au=[(float(str(e).split(' ')[0])*0.239006)/627.51 for e in np.array(energy_kcal)]
                
        self.potential_energy.append(energy_kcal)
        self.torsions.append(molfname.split('dih_')[-1].split('_deg')[0])

        
        minpositions = simulation.context.getState(getPositions=True).getPositions()
        ofile=os.path.join(self.outdir, molfile.split('/')[-1].split('.')[0]+"_mm.pdb")
        app.PDBFile.writeFile(modeller.topology, minpositions, open(ofile, 'w'))
        

        minposition=np.array(minpositions)
        minpos=np.zeros_like(minpositions,dtype=float)
        for ii,cq in enumerate(minpositions):
            xyz=np.array([float(str(crd).split(' ')[0]) for crd in np.array(cq)])
            minpos[ii]=xyz


  
    return  self.potential_energy, self.torsions, minpos
  
  
  
  
  
  
  
  
