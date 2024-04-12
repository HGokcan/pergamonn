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


class perform_openmm_min:
    #def perform_openmm_min(topf,crdf,
    #                   opttol=4.184,
    #                   restrain=True, 
    #                   relax='ter'):
    def __init__(self,filename,topf,crdf,opttol=4.184,nsteps=None,
                      restrain=True,
                      relax='sc',silent=True,clean=True): 
         
       self.obase=filename   
       self.topf=topf
       self.crdf=crdf
       self.opttol=opttol 
       self.nsteps=nsteps
       self.restrain=True
       self.relax=relax
       self.silent=silent
       self.clean=clean
                             
    def run(self):
    
       # load in Amber input files
       prmtop = app.AmberPrmtopFile(self.topf)
       inpcrd = app.AmberInpcrdFile(self.crdf)

       #obase=topf.strip('.top')+'_openmm_min'
       if(self.relax=='ter'): output_base = self.obase+"_min_caps" 
       elif(self.relax=='sc'): output_base = self.obase+"_min_SC" 
       output_min = output_base + '.pdb'
       minlogger = output_base + '.logger'
      
       if(self.silent):
          old_stdout = sys.stdout
          minlog_file = open(minlogger,"w")
          sys.stdout = minlog_file    
       
       # prepare system and integrator
       system = prmtop.createSystem(constraints=app.HBonds, rigidWater=True,
                                    removeCMMotion=False,
                                    hydrogenMass=4*unit.amu)
          
       if(self.restrain):
         restraint = CustomExternalForce('k*periodicdistance(x, y, z, x0, y0, z0)^2')
         system.addForce(restraint)
         restraint.addGlobalParameter('k', 100.0*unit.kilojoules_per_mole/(unit.nanometer**2))
         restraint.addPerParticleParameter('x0')
         restraint.addPerParticleParameter('y0')
         restraint.addPerParticleParameter('z0')
      
         if(self.relax=='ter'): #relax ACE and NME caps while restraining all atoms
            for atom in prmtop.topology.atoms():
                if (atom.residue.name != 'ACE' and atom.residue.name != 'NME'):
                    restraint.addParticle(atom.index, inpcrd.positions[atom.index])
                    print('Add restrain to %5s of %5s'%(atom.name,atom.residue.name))
                
         elif(self.relax=='sc'): #relax side chains while restraining backbones
            backbones=['CA']
            for atom in prmtop.topology.atoms():
                if (atom.name == 'CA' or 
                    (atom.residue.name == 'NME' and atom.name=='C') or
                    (atom.residue.name == 'ACE' and atom.name=='CH3')):
                    restraint.addParticle(atom.index, inpcrd.positions[atom.index])
                    print('Add restrain to %5s of %5s'%(atom.name,atom.residue.name))
      
      
       friction_coeff = 1.0 / unit.picosecond
       step_size = 0.002 * unit.picoseconds
      
       integrator = mm.LangevinIntegrator(300*unit.kelvin, friction_coeff, step_size)
      
       # prepare simulation
       simulation = app.Simulation(prmtop.topology, system, integrator)
       simulation.context.setPositions(inpcrd.positions)
      
       #print(simulation.context.getState(getPositions=True).getPositions())
       # minimize
       print('Minimizing...')
       tol=self.opttol*unit.kilojoules_per_mole
       if(self.nsteps is not None):
          print(' tolerance=%.3f and maxIteration=%d'%(self.opttol,self.nsteps))         
          simulation.minimizeEnergy(tolerance=tol,
                                    maxIterations=self.nsteps)
       else:      
          print(' tolerance=%.3f'%(self.opttol)) 
          simulation.minimizeEnergy(tolerance=tol) 
      
       # Write out the minimised PDB.
       with open(output_min, 'w') as outfile:
            app.PDBFile.writeFile(prmtop.topology, 
                                  simulation.context.getState(getPositions=True).getPositions(), 
                                  file=outfile, keepIds=True)
      
       if(self.silent):
          sys.stdout = old_stdout
          minlog_file.close()
       
       if self.clean and self.silent: os.remove(minlogger)
      
       return output_min



