import os
import sys
import numpy as np
import math
from openbabel import pybel
import parmed

from openmmml.mlpotential import MLPotential
from amber_openmm_tools.openmm_aimnet2potential import AIMNet2PotentialImplFactory

from openmm import LangevinIntegrator
from openmm.unit import *
from openmm import PeriodicTorsionForce
from openmm import CustomTorsionForce

from openmm.app import PDBFile
from openmm.app import Simulation
from openmm.app import NoCutoff
from openmm.app import HBonds
from openmm.app import PDBReporter
from openmm.app import StateDataReporter
from openmm.app import Modeller
from openff.toolkit import Molecule, Topology

class aimnet_mm:

  def __init__(self,insdf,
                    model_path,
                    temperature=300,
                    timestep=0.5,
                    system_type="gas",
                    maxstep=5000,
                    restrain_dihs=None,
                    output_dir=None,
                    charges=None,
                    torval=None):




    self.insdf=insdf
    self.model_path=model_path
    self.temperature=temperature
    self.timestep=timestep
    self.system_type=system_type
    self.maxstep=maxstep
    self.restrain_dihs=restrain_dihs
    self.output_dir=output_dir     
    self.charges=charges
    self.initsdf=[self.insdf]
    self.initpdb=[]
    self.torval=torval
    
    
    self.system=None
    self.periodicity=1 
    self.forcefield=None
    self.simulation=None
    
    self.minE=[]
    self.outpdbs=[]
    self.minxyz=[]
    self.topologies=[]
    
    if(self.output_dir is None): self.output_dir=os.getcwd()
    else:
      if not os.paths.exists(self.output_dir): os.mkdir(self.output_dir)
    
    if self.insdf.split('.')[-1]=='pdb': 
       self.intype='pdb'
       self.initpdb=[self.insdf]
       
    else: self.intype='sdf'
 
  def get_arrays(self):
  
    mols = list(pybel.readfile('sdf', self.insdf))        
    self.charges = np.array([mol.charge for mol in mols])     

    #if there are more than 1 molecule
    #save them separately
    if(len(mols)>1):
       self.initsdf=[]
       for mol in mols:
           mtitle=mol.title.replace(" ","_")
           molout=os.path.join(self.output_dir,mtitle+".sdf") 
           self.initsdf.append(molout)
           with open(molout, 'w') as f_out:
                f_out.write(mol.write('sdf'))       

            
  def parmed_sdf2pdb(self):  

    for i,sdf in enumerate(self.initsdf):
   
        mol=parmed.load_file(sdf, structure=True) 
        pdb=sdf.split(".")[0]+".pdb"
        mol.save(pdb, overwrite=True)
        self.initpdb.append(pdb)
        if(sdf!=self.insdf): os.remove(sdf)

  def sdf2pdb(self): 
      for i,sdf in enumerate(self.initsdf):
          ligmol = Molecule.from_file(sdf)
          pdb=sdf.split(".")[0]+".pdb"
          Molecule.to_file(ligmol,pdb, file_format="PDB")
          self.initpdb.append(pdb)
          if(sdf!=self.insdf): os.remove(sdf)

          
  def register_aimnet(self,charge):   
     
    MLPotential.registerImplFactory('aimnet2', AIMNet2PotentialImplFactory())
    self.forcefield = MLPotential('aimnet2', modelPath=self.model_path, charge=charge)
  
    
  def get_system(self,pdb):
  
    # Create system based on system_type
    if self.system_type == "gas":
        self.system = self.forcefield.createSystem(pdb.topology, nonbondedMethod=NoCutoff, constraints=HBonds)
    elif self.system_type == "solvent":
        self.system = self.forcefield.createSystem(pdb.topology, nonbondedCutoff=15*angstrom, constraints=HBonds)
    else:
        raise ValueError(f"Unknown system type '{system_type}'.")


  def restrain_tor(self):

    """  
    restraint = PeriodicTorsionForce()
    self.system.addForce(restraint)
    for d in self.restrain_dihs:
        #print(f"Applying restraints to {d[0]}-{d[1]}-{d[2]}-{d[3]}")
        restraint.addTorsion(d[0], d[1], d[2], d[3], 
                             self.periodicity, 
                             0*radians, 
                             1000*kilojoules_per_mole)
                             
                             
    """
    #we need to be careful about torval when we have multiple torsions
    #for now it is ok
    for d in self.restrain_dihs:
       energy_expression = "k*(1-cos(periodicity*theta-theta0))"
       custom_torsion_force = CustomTorsionForce(energy_expression)
       custom_torsion_force.addGlobalParameter("k", 1000)
       custom_torsion_force.addGlobalParameter("periodicity", 1)
       custom_torsion_force.addGlobalParameter("theta0", math.radians(self.torval))
       custom_torsion_force.addTorsion(d[0], d[1], d[2], d[3])     
       self.system.addForce(custom_torsion_force)

      
  
  def set_sim(self,pdb):
    integrator = LangevinIntegrator(self.temperature * kelvin, 1.0 / picosecond, 
                                    self.timestep * femtosecond)
                                                
    self.simulation = Simulation(pdb.topology, self.system, integrator)
    self.simulation.context.setPositions(pdb.positions)

                      
  def minimize(self,pdb,inpdb):
    E0=self.simulation.context.getState(getEnergy=True).getPotentialEnergy()                                           
    #print(f'Minimizing energy for {fname} (charge={charge}) ... MaxIterations: {maxstep}')
    #10kilojoule/mole is approximately 0.004 hartrees, this is default
    #5kilojoule/mole is approximately 0.002 hartrees
    opttol=0.001 #*kilojoule/mole ??? this is in parametrizani
    #opttol=5
    self.simulation.minimizeEnergy(tolerance=float(opttol),maxIterations=self.maxstep)

    outpdb=inpdb.split('.')[0] + '_aimnet2_min.pdb'
     
   
    state=self.simulation.context.getState(getPositions=True,getEnergy=True)
    Elast=state.getPotentialEnergy() / kilocalories_per_mole
    positions=state.getPositions()

    with open(outpdb, 'w') as f:
        PDBFile.writeFile(pdb.topology, 
                          positions, 
                          file=f)  

        

    self.minE.append(Elast)    
    self.outpdbs.append(outpdb)
    self.minxyz.append(positions)
    self.topologies.append(pdb.topology)


  def run(self):
    
    if(self.intype=='sdf' and self.charges is None):
       self.get_arrays()
       #self.sdf2pdb()

    for i,inf in enumerate(self.initsdf):    
       fname=inf.split('.')[0].split('/')[-1]        
       ligmol = Molecule.from_file(inf)
       ligtop = ligmol.to_topology()
       modeller = Modeller(ligtop.to_openmm(), ligtop.get_positions().to_openmm())

       chg=self.charges[i]
       
       self.register_aimnet(chg)
       self.get_system(modeller)
       
       if(self.restrain_dihs is not None):
          self.restrain_tor()
       
       self.set_sim(modeller)
       self.minimize(modeller,inf)
       
       

    return self.minE,self.outpdbs,self.minxyz ,self.topologies

  
"""  
    
mpath='/Users/gokcan/Documents/GitRepos/simulate_with_openmm/aimnet_models/'
model_path=mpath+'aimnet2_wb97m-d3_0.jpt'

insdf=sys.argv[1]
restrain_dihs=[[6,7,8,9],[9,8,10,15]]
mols = list(pybel.readfile('sdf', insdf))
charges = np.array([mol.charge for mol in mols])

if(len(mols)>1):
   molouts=[]
   for mol in mols:
       mtitle=mol.title.replace(" ","_")
       molout=mtitle+".sdf" 
       molouts.append(molout)
       with open(molout, 'w') as f_out:
            f_out.write(mol.write('sdf'))       
            
else:molouts=[insdf]
          
for i,sdf in enumerate(molouts):
   
    mol=parmed.load_file(sdf, structure=True) 
    pdb=sdf.split(".")[0]+".pdb"
    mol.save(pdb, overwrite=True)
    
    run_md(pdb,model_path,charges[i],restrain_dihs=restrain_dihs)
    
    if(len(mols)>1): os.remove(sdf)
    os.remove(pdb)
    
"""      
    

