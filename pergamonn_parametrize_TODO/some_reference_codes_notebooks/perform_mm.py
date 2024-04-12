import os,sys,math
import glob
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from rdkit import Chem
"""
import openmm as mm
from openmm import *

from openmm import app
from openmm.app import *
from openmm.app import HBonds, NoCutoff, PDBFile, Modeller
from openmm.app import ForceField

from openmm import unit
from openmm.unit import *


# Imports from the toolkit
import openff.toolkit
from openff.toolkit.topology import Molecule, Topology
from openff.toolkit.typing.engines.smirnoff import ForceField
from openff.toolkit import Molecule

from openmmforcefields.generators import SMIRNOFFTemplateGenerator
from openmmforcefields.generators import GAFFTemplateGenerator
from openff.toolkit.utils import get_data_file_path

import pytraj as pt
import parmed
#from mdtraj.geometry import dihedral
import xml.etree.ElementTree as ET
#xml = openmm.XmlSerializer.serialize(system)
#root = ET.fromstring(xml)
"""
import openff.toolkit
from openff.toolkit.topology import Molecule, Topology
from openff.toolkit.typing.engines.smirnoff import ForceField
from openff.toolkit.utils import get_data_file_path

import openmm as mm
from openmm import *
from openmm.app import *
from openmm.unit import *

from openmm import app, unit
from openmm.app import HBonds, NoCutoff, PDBFile
from openmm.app import PDBFile
from openmmforcefields.generators import SMIRNOFFTemplateGenerator
from openmmforcefields.generators import GAFFTemplateGenerator

from openmm.app import ForceField

import pytraj as pt
import parmed
from mdtraj.geometry import dihedral
import xml.etree.ElementTree as ET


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
     
#def register_lig(smiles,type_generator,small_ff): 
    #molecule = Molecule.from_smiles(smiles)
    
def register_lig(sdffile,type_generator,small_ff): 

    molecule=Molecule.from_file(sdffile,file_format='sdf')
    
    # Teach OpenMM about the ligand molecule and force field
    ligand_generator = type_generator + "TemplateGenerator(forcefield=" + small_ff + ", molecules=[molecule])"
    print("type_generator: ", type_generator)
    print("ligand_generator: ", ligand_generator)
    
    type_generator_options = eval(ligand_generator)
    print("type_generator_options: ", type_generator_options.generator)
    
    # Create an OpenMM ForceField object with AMBER ff14SB and TIP3P with compatible ions
    #forcefield = ForceField('amber99sb.xml')
    #forcefield = ForceField('amber14-all.xml')
    amber_forcefields = ['amber/protein.ff14SB.xml', 'amber/tip3p_standard.xml', 'amber/tip3p_HFE_multivalent.xml']
    forcefield = ForceField(*amber_forcefields)
    
    # Register the  template generator
    forcefield.registerTemplateGenerator(type_generator_options.generator)
    
    
    '''
    ff=forcefield
    for atom in ff._atomTypes:
       print(ff._atomTypes[atom].name,
          ff._atomTypes[atom].element,
          ff._atomTypes[atom].mass,
          ff._atomTypes[atom].atomClass)
    '''
                  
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
                    registered_ff=[],
                    dict_params=None):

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
              molfiles.append(f)
        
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

    '''
    ff=registered_ff[0]
    for atom in ff._atomTypes:
       print(ff._atomTypes[atom].name,
          ff._atomTypes[atom].element,
          ff._atomTypes[atom].mass,
          ff._atomTypes[atom].atomClass)
    
    '''
    self.dict_params=dict_params

  
  def get_mm_torlist(self):
  
    torlist=[]

    for i,molfile in enumerate(self.molfiles):
        
        mol_torlist=[]
        
        molecule=Molecule.from_file(molfile,file_format='sdf')
            
        molfname=molfile.split('/')[-1].split('.sdf')[0]
        mol_top = molecule.to_topology()
        modeller = Modeller(mol_top.to_openmm(), mol_top.get_positions().to_openmm())
            
        system = self.registered_ff[i].createSystem(modeller.topology, 
                                         nonbondedCutoff=1*nanometer, 
                                         constraints=HBonds)
        

        dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
        for i in range(dih.getNumTorsions()):
           particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
           mol_torlist.append([particle1, particle2, particle3, particle4])
           
        torlist.append(mol_torlist)   

    return torlist        
             
  def run(self):

    
    for i,molfile in enumerate(self.molfiles):
        
        molecule=Molecule.from_file(molfile,file_format='sdf')
        for bond in molecule.bonds:
            print('bond:',bond)
                    
        molfname=molfile.split('/')[-1].split('.sdf')[0]
        
        tatoms=molfname.split('dih_')[-1].split('_deg')[0].split('_')
        datoms=[int(float(t)) for t in tatoms]      
        deg=float(molfname.split('_')[-1])
        
        print('%s'%("*"*50))
        print('Running MM min torsion=[%d,%d,%d,%d] dih=%.2f'%(datoms[0],datoms[1],datoms[2],datoms[3],deg))
        
        mol_top = molecule.to_topology()
        modeller = Modeller(mol_top.to_openmm(), mol_top.get_positions().to_openmm())

        #for atom in modeller.topology.atoms(): print(atom, type(atom))
        #for atom in self.registered_ff[i]._atomTypes:
        #    print(self.registered_ff[i]._atomTypes[atom].atomClass)
            
        system = self.registered_ff[i].createSystem(modeller.topology, 
                                         nonbondedCutoff=1*nanometer, 
                                         constraints=HBonds)
        

        if(self.dict_params is not None):
           
           '''
           dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
           for i in range(dih.getNumTorsions()):
              particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
              print('FULL: [%d,%d,%d,%d], %s, %s, %s'%(particle1, particle2, particle3, particle4,str(periodicity), str(phase), str(k)))
           print('=======================')
           for i in range(dih.getNumTorsions()):
              particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
              if particle2 == int(datoms[1]) and particle3 == int(datoms[2]): 
                  print('init : torsion=[%d,%d,%d,%d] dih=%.2f --> [%d,%d,%d,%d], pn=%s, ph=%s, pk=%s'%(datoms[0],datoms[1],datoms[2],
                                                                                                datoms[3],deg,
                                                                                                particle1, particle2, particle3, particle4, 
                                                                                                str(periodicity), str(phase), str(k)))
              elif particle2 == int(datoms[2]) and particle3 == int(datoms[1]):  
                  print('init : torsion=[%d,%d,%d,%d] dih=%.2f --> [%d,%d,%d,%d], pn=%s, ph=%s, pk=%s'%(datoms[0],datoms[1],datoms[2],
                                                                                                datoms[3],deg,
                                                                                                particle1, particle2, particle3, particle4, 
                                                                                                str(periodicity), str(phase), str(k)))
           print('=============\n')
           print("Edihedral=pk * (1 + math.cos(math.radians(pn*dihedral-ph)))\n")
           '''  
           
           dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0] 
           for i in range(dih.getNumTorsions()):
              particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
              #not in original:
              if ( (particle2 == int(datoms[1]) and particle3 == int(datoms[2])) or 
                   (particle3 == int(datoms[1]) and particle2 == int(datoms[2]))):
                
                   #print(particle1, particle2, particle3, particle4)
                   if((particle1==int(datoms[0]) and particle4==int(datoms[3])) or
                      (particle1==int(datoms[3]) and particle4==int(datoms[0]))): 
                         
                       particle2update=[particle1, particle2, particle3, particle4]  
                       datoms=particle2update

            
        xml = openmm.XmlSerializer.serialize(system)
        root = ET.fromstring(xml)
        '''
        if(self.dict_params is not None and int(deg)==0):
           print(xml)
           
           bonds=[f for f in system.getForces() if isinstance(f, HarmonicBondForce)][0]
           for i in range(bonds.getNumBonds()):
              #print(bonds.getBondParameters(i))
              p1,p2,r_e,dk=bonds.getBondParameters(i)
              print(p1,p2,r_e,dk)
        '''                  
        
        
        for i, f in enumerate(system.getForces()):
           f.setForceGroup(i)


        energy_expression = "k*(1-cos(periodicity*theta-theta0))"
        custom_torsion_force = CustomTorsionForce(energy_expression)
        custom_torsion_force.addGlobalParameter("k", int(self.force_const))
        custom_torsion_force.addGlobalParameter("periodicity", 1)
        custom_torsion_force.addGlobalParameter("theta0", math.radians(deg))
        custom_torsion_force.addTorsion(int(datoms[0]), int(datoms[1]), int(datoms[2]), int(datoms[3]))     
        system.addForce(custom_torsion_force)


        if(self.dict_params is not None):
           dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
           count = 0
           for k,v in self.dict_params.items():
               PK_IDIVF, PHASE, PN = v
               dih.addTorsion(int(datoms[0]), int(datoms[1]), int(datoms[2]), int(datoms[3]), PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
               count += 1        

        integrator = LangevinIntegrator(300*kelvin, 1/picosecond, 0.002*picoseconds)
        simulation = Simulation(modeller.topology, system, integrator)
        simulation.context.setPositions(modeller.positions)

        if self.dihedral_potE == "0":
        
          dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
          
          for i in range(dih.getNumTorsions()):
            
            particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
            ##############################
            #GET ORIGINAL PARAMETERS HERE
            ##############################
                        
            if particle2 == int(datoms[1]) and particle3 == int(datoms[2]):  
              #in original I do not have the following if
              if((particle1==int(datoms[0]) and particle4==int(datoms[3])) or
                 (particle1==int(datoms[3]) and particle4==int(datoms[0]))):                                
                                    
                 dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 1, 0, 0)
                 dih.updateParametersInContext(simulation.context)

                 
            elif particle2 == int(datoms[2]) and particle3 == int(datoms[1]):            
              #in original I do not have the following if
              if((particle1==int(datoms[0]) and particle4==int(datoms[3])) or
                 (particle1==int(datoms[3]) and particle4==int(datoms[0]))):         
                 
                 dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 1, 0, 0)
                 dih.updateParametersInContext(simulation.context)
                
              
            else:
              pass
        else:
          pass

        o_tstr="_mm.pdb"
        if(self.dict_params is not None):
          o_tstr="_mm_fit.pdb" 
          dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
          a = (dih.getNumTorsions() - 1) - count
          b = 0
          for k,v in self.dict_params.items():
            PK_IDIVF, PHASE, PN = v
            b += 1
            #print(PN, PHASE,math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
            
            dih.setTorsionParameters(a+b, particle1, particle2, particle3, particle4, PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
            dih.updateParametersInContext(simulation.context)
          
          dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
          
          '''  
          for i in range(dih.getNumTorsions()):
            particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
            
                        
            if (particle2 == int(datoms[1]) and particle3 == int(datoms[2]) and int(deg)==0):
               #print('in dictp:',particle1, particle2, particle3, particle4,'p2update=',particle2update,'datoms=',datoms)
               print('updated : torsion=[%d,%d,%d,%d] dih=%.2f --> [%d,%d,%d,%d], pn=%s, ph=%s, pk=%s'%(datoms[0],datoms[1],datoms[2],
                                                                                                datoms[3],deg,
                                                                                                particle1, particle2, particle3, particle4, 
                                                                                                str(periodicity), str(phase), str(k)))
                                                                                                  
            elif (particle2 == int(datoms[2]) and particle3 == int(datoms[1]) and int(deg)==0): 
               #print('in dictp:',particle1, particle2, particle3, particle4,'p2update=',particle2update,'datoms=',datoms)
               print('updated : torsion=[%d,%d,%d,%d] dih=%.2f --> [%d,%d,%d,%d], pn=%s, ph=%s, pk=%s'%(datoms[0],datoms[1],datoms[2],
                                                                                                datoms[3],deg,
                                                                                                particle1, particle2, particle3, particle4, 
                                                                                                str(periodicity), str(phase), str(k)))
            

          '''           
        #print('%s'%("*"*50))
                
        simulation.minimizeEnergy(tolerance=float(self.opt_tol)*kilojoule/mole, maxIterations=int(1000000))
        energy_kcal =  (simulation.context.getState(getEnergy=True).getPotentialEnergy())

                
        self.potential_energy.append(energy_kcal)
        self.torsions.append(molfname.split('dih_')[-1].split('_deg')[0])

        
        minpositions = simulation.context.getState(getPositions=True).getPositions()
        ofile=os.path.join(self.outdir, molfile.split('/')[-1].split('.')[0]+o_tstr)
        app.PDBFile.writeFile(modeller.topology, minpositions, open(ofile, 'w'))
        

        minposition=np.array(minpositions)
        minpos=np.zeros_like(minpositions,dtype=float)
        for ii,cq in enumerate(minpositions):
            xyz=np.array([float(str(crd).split(' ')[0]) for crd in np.array(cq)])
            minpos[ii]=xyz


  
    return  self.potential_energy, self.torsions, minpos
  
  
  
  
  
  
  
  
