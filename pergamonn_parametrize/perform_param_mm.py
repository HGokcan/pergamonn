import os,sys,math
import glob
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from rdkit import Chem

import openff.toolkit
from openff.toolkit.topology import Molecule, Topology


import openmm as mm
from openmm import *
from openmm.app import *
from openmm.unit import *

from openmm import app, unit
from openmm.app import HBonds, NoCutoff, PDBFile
from openmm.app import PDBFile

from openmmforcefields.generators import GAFFTemplateGenerator

from openmm.app import ForceField

import pytraj as pt
import parmed
from mdtraj.geometry import dihedral
import xml.etree.ElementTree as ET

from pergamonn_parametrize.get_aimnet_charges import get_aimnet_charges
import os,sys
import numpy as np

       
class get_mm_ener:

  def __init__(self,position,
                    topology,
                    torsions,
                    lig_ff,
                    dihedral_potE="0",
                    dict_params=None,
                    force_const=1000):
                    
    #self.inpdb=inpdb
    self.positions=position
    self.topology=topology
    self.torsions=torsions
    self.lig_ff=lig_ff
    self.dihedral_potE=dihedral_potE
    self.dict_params=dict_params
    self.force_const=force_const      
      
  def run(self):


    modeller = Modeller(self.topology, self.positions)
    system = self.lig_ff.createSystem(modeller.topology, 
                                      nonbondedCutoff=1*nanometer, 
                                      constraints=HBonds)

    
    #enters only after fitting
    #this is to make sure of the input torsion and torsion in the FF is same
    #so basically we are making sure of atom order
    if(self.dict_params is not None):
       dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0] 
       for i in range(dih.getNumTorsions()):
           particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
           #not in original:
           if ( (particle2 == int(self.torsions[1]) and particle3 == int(self.torsions[2])) or 
                (particle3 == int(self.torsions[1]) and particle2 == int(self.torsions[2]))):
                
                if((particle1==int(self.torsions[0]) and particle4==int(self.torsions[3])) or
                   (particle1==int(self.torsions[3]) and particle4==int(self.torsions[0]))): 
                         
                    particle2update=[particle1, particle2, particle3, particle4]  
                    torsions=particle2update
                       

    xml = openmm.XmlSerializer.serialize(system)
    root = ET.fromstring(xml)  

    """
    #define custom torsion force 
    for i, f in enumerate(system.getForces()):
           f.setForceGroup(i)


    energy_expression = "k*(1-cos(periodicity*theta-theta0))"
    custom_torsion_force = CustomTorsionForce(energy_expression)
    custom_torsion_force.addGlobalParameter("k", int(self.force_const))
    custom_torsion_force.addGlobalParameter("periodicity", 1)
    custom_torsion_force.addGlobalParameter("theta0", math.radians(deg))
    custom_torsion_force.addTorsion(int(self.torsions[0]), int(self.torsions[1]), int(self.torsions[2]), int(self.torsions[3]))     
    system.addForce(custom_torsion_force)
    """
        
    #enters only after fitting
    #we basically define new dihedral parameter set
    #this actually doesnt care what the values as since we will update them later on
    #it basically makes sure our FF has these dihedrals
    if(self.dict_params is not None):
        dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
        count = 0
        for k,v in self.dict_params.items():
               
            PK_IDIVF, PHASE, PN = v
            #print("k,v",k,v,PK_IDIVF, PHASE, PN)
            dih.addTorsion(int(self.torsions[0]), int(self.torsions[1]), int(self.torsions[2]), int(self.torsions[3]), PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
            count += 1        

    #define systems
    integrator = LangevinIntegrator(300*kelvin, 1/picosecond, 0.002*picoseconds)
    #simulation = Simulation(modeller.topology, system, integrator)
    #simulation.context.setPositions(modeller.positions)
    simulation = Simulation(modeller.topology, system, integrator)
    simulation.context.setPositions(modeller.positions)
    
    
    #we defined custom torsion FF set  
    #now we need to update the simulation context, 
    #put these new torsion into it, 
    #and set the any parameter to zero 
    if self.dihedral_potE == "0":
        
        dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
          
        for i in range(dih.getNumTorsions()):
            
            particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
            ##############################
            #GET ORIGINAL PARAMETERS HERE
            ##############################
                               
        if particle2 == int(self.torsions[1]) and particle3 == int(self.torsions[2]):                         
            dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 1, 0, 0)
            dih.updateParametersInContext(simulation.context)
                 
        elif particle2 == int(self.torsions[2]) and particle3 == int(self.torsions[1]):                              
            dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 1, 0, 0)
            dih.updateParametersInContext(simulation.context)
          
        else:
            pass
    else:
        pass

    #after we set all to zero, and updating the context
    #we can now use fitted values we computed 
    if(self.dict_params is not None):
       dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
       a = (dih.getNumTorsions() - 1) - count
       b = 0
       for k,v in self.dict_params.items():
          PK_IDIVF, PHASE, PN = v
          b += 1

          dih.setTorsionParameters(a+b, particle1, particle2, particle3, particle4, PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
          dih.updateParametersInContext(simulation.context)
          
       dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]


    energy_kcal =  (simulation.context.getState(getEnergy=True).getPotentialEnergy()) / kilocalories_per_mole

    
    return energy_kcal
    
  
  
  
  
  
  
  
  
