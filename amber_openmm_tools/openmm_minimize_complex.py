"""
Run energy minimization for a complex. 
if restrain is true (default):
   relax='ter' will restrain all atoms except for ACE and NME
   relax='sc'  will retrain CA, 
               CH3 of ACE and C of NME
               while minimizing remaining atoms

How to call:
from openmm_minimize_complex import perform_openmm_min

output_min=perform_openmm_min(topf,crdf,opttol=4.184,restrain=True,relax='ter')
or
output_min=perform_openmm_min(topf,crdf,opttol=4.184,restrain=True,relax='sc')
"""


from openmm import app
import openmm as mm
from openmm import unit
from openmm import CustomExternalForce
import sys,os
from openff.toolkit import Molecule

class perform_openmm_min:
    def __init__(self,filename,topf,crdf,ligname='LIG',
                      opttol=4.184,nsteps=None,
                      restrain=True,
                      relax='sc',implicit=None,
                      silent=True,clean=True): 
         
       self.obase=filename   
       self.topf=topf
       self.crdf=crdf
       self.opttol=opttol 
       self.nsteps=nsteps
       self.restrain=True
       self.relax=relax
       self.silent=silent
       self.clean=clean
       self.implicit=implicit
       self.ligname=ligname
     
    def get_implicit_model(self):
        if(self.implicit=='HCT'): model=app.HCT  
        elif(self.implicit=='OBC1'): model=app.OBC1 
        elif(self.implicit=='OBC2'): model=app.OBC2 
        elif(self.implicit=='GBn'): model=app.GBn 
        elif(self.implicit=='GBn2'): model=app.GBn2      
        else: model=None
        
        return model                  


    def run(self):
    
       # load in Amber input files
       prmtop = app.AmberPrmtopFile(self.topf)
       inpcrd = app.AmberInpcrdFile(self.crdf)

       #obase=topf.strip('.top')+'_openmm_min'
       if(self.relax=='ter'): output_base = self.obase+"_min_caps" 
       elif(self.relax=='sc'): output_base = self.obase+"_min_SC" 
       output_min = output_base + '.pdb'
       
       # prepare system and integrator
     
       if(self.implicit is None):
          print('Setting up system in vacuo...', file=sys.stdout , flush=True)
          system = prmtop.createSystem(constraints=app.HBonds, rigidWater=True,
                                       hydrogenMass=4*unit.amu)
       else:
          print('Setting up system with implicit solvent...', file=sys.stdout , flush=True)
          impl=self.get_implicit_model()
          system = prmtop.createSystem(constraints=app.HBonds, 
                                       implicitSolvent=impl,
                                       solventDielectric=78.5,
                                       hydrogenMass=4*unit.amu)
                   
                                                                                      
       if(self.restrain):

         restraint = CustomExternalForce('k*periodicdistance(x, y, z, x0, y0, z0)^2')
         system.addForce(restraint)
         restraint.addGlobalParameter('k', 100.0*unit.kilojoules_per_mole/(unit.nanometer**2))
         restraint.addPerParticleParameter('x0')
         restraint.addPerParticleParameter('y0')
         restraint.addPerParticleParameter('z0')
      
         if(self.relax=='ter'): #relax ACE and NME caps while restraining all atoms
            print('Adding restraints to terminal ACE & NME atoms...', file=sys.stdout , flush=True)
            print('  k=%s'%(str(100.0*unit.kilojoules_per_mole/(unit.nanometer**2))))
            for atom in prmtop.topology.atoms():
                if (atom.residue.name != 'ACE' and atom.residue.name != 'NME'):
                    restraint.addParticle(atom.index, inpcrd.positions[atom.index])

         elif(self.relax=='sc'): #relax side chains while restraining backbones
            backbones=['CA','C','N','O']
            print('Adding restraints to backbone atoms (CA,C,N,O)...', file=sys.stdout , flush=True)
            print('  k=%s'%(str(100.0*unit.kilojoules_per_mole/(unit.nanometer**2))))
            for atom in prmtop.topology.atoms():
                #if (atom.name == 'CA' or 
                if (atom.name in backbones or 
                    (atom.residue.name == 'NME' and atom.name=='C') or
                    (atom.residue.name == 'ACE' and atom.name=='CH3')):
                    restraint.addParticle(atom.index, inpcrd.positions[atom.index])
                    #print('Add restrain to %5s of %5s'%(atom.name,atom.residue.name))
      
      
       friction_coeff = 1.0 / unit.picosecond
       step_size = 0.002 * unit.picoseconds
      
       integrator = mm.LangevinIntegrator(300*unit.kelvin, friction_coeff, step_size)
      
       # prepare simulation
       simulation = app.Simulation(prmtop.topology, system, integrator)
       simulation.context.setPositions(inpcrd.positions)

       ligatoms=[atom for atom in prmtop.topology.atoms() if(atom.residue.name == 'LIG')]
       simpos=[simulation.context.getState(getPositions=True).getPositions()[atom.index] for atom in ligatoms] 
     
       # minimize
       print('Minimizing...', file=sys.stdout , flush=True)

       simulation.minimizeEnergy(maxIterations=self.nsteps)
      
       #print('output_min: ', output_min, file=sys.stdout , flush=True)
       
       # Write out the minimised PDB.
       with open(output_min, 'w') as outfile:
            app.PDBFile.writeFile(prmtop.topology, 
                                  simulation.context.getState(getPositions=True).getPositions(), 
                                  file=outfile, keepIds=True)
      
       #get coordinates of ligand only
       ligatoms=[atom for atom in prmtop.topology.atoms() if(atom.residue.name == self.ligname)]
       simpos=[simulation.context.getState(getPositions=True).getPositions()[atom.index] for atom in ligatoms]
       min_coord=[]
       for q in simpos:
           qa=q.value_in_unit(unit.angstrom)
           x=float(str(qa[0]).split('=')[-1])
           y=float(str(qa[1]).split('=')[-1])
           z=float(str(qa[2]).split('=')[-1])
           min_coord.append([x,y,z])

      
       return output_min,min_coord



