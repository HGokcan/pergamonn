#@title **Building the new topology**:

#@markdown Select the program of your choice:

#program = "All" #@param ["All", "AMBER", "GROMACS", "OpenMM"]

from openff.toolkit.topology import Molecule, Topology
import parmed
from openmm import *
from openmm.app import *
from openmm.unit import *

class new_topology:

    def __init__(self,infile,savedir,
                      dict_params,
                      tor_ids,
                      registered_ff):

       self.infile=infile
       
       sdirn='parametrized_topologies'
       self.savedir=os.path.join(savedir,sdirn)
       if (not os.path.exists(self.savedir)): os.mkdir(self.savedir)
       
       
       self.dict_params_list=dict_params
       self.datoms_list=tor_ids
       self.registered_ff=registered_ff
       fhead=self.infile.split('/')[-1].split('.sdf')[0]
       self.file_head=os.path.join(self.savedir,fhead)
      

    def generate(self):
  
       molfname=self.infile.split('.sdf')[0]
       
       #topology = pdbfile.topology
       molecule = Molecule.from_file(self.infile,file_format='sdf')
       mol_top = molecule.to_topology()
       modeller = Modeller(mol_top.to_openmm(), mol_top.get_positions().to_openmm())
   
       # Create the Open Forcefield Topology.
       omm_system = self.registered_ff.createSystem(modeller.topology)
       integrator = LangevinIntegrator(300*kelvin, 1/picosecond, 0.002*picoseconds)
      
       #WRITE INITIAL FILES
       #we are saving topology, coordinate and pdb files
       self.file_head=self.file_head
       parmed_structure = parmed.openmm.load_topology(modeller.topology, omm_system, modeller.positions)
       parmed_structure.save(self.file_head+'_amber_0.prmtop', overwrite=True)
       parmed_structure.save(self.file_head+'_amber_0.inpcrd', overwrite=True)
       parmed_structure.save(self.file_head+'_amber_0.mol2', overwrite=True)
 
     
       # Convert OpenMM System to a ParmEd structure.  
       #first we want to add all dihedrals we fitted
       #dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
       #count = 0
       for idx,tors in enumerate(self.datoms_list):
           dict_params=self.dict_params_list[idx]
           a1=tors[0]
           a2=tors[1]
           a3=tors[2]
           a4=tors[3]
           
           dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]

           count = 0

           print('\n',sys.stdout,flush=True)
           print('%s\n'%('x'*50),sys.stdout,flush=True)   
           #mmtorlist=self.get_mm_torlist()
           #for mmtor in mmtorlist:
           #   print(mmtor,sys.stdout,flush=True) 
           #print('%s\n'%('x'*50),sys.stdout,flush=True)     
           #dih = [f for f in system.getForces() if isinstance(f, PeriodicTorsionForce)][0]   
           #print('Initial dih parameters',file=sys.stdout,flush=True )

           #print('Initial dih parameters')
           initial_dih_params=[]
           for i in range(dih.getNumTorsions()):
              p1,p2,p3,p4,per,phase,k=dih.getTorsionParameters(i)     
              myparams0=[p1,p2,p3,p4,per,phase,k] 
              initial_dih_params.append(myparams0)    
              #print(dih.getTorsionParameters(i), sys.stdout,flush=True)
              #print('%7d %7d %7d %7d %7.6f %7.6f %7.6f'%(p1,p2,p3,p4,per,phase,k),sys.stdout,flush=True)
           #print('%s\n'%('x'*50),file=sys.stdout,flush=True) 
                             
           
           for k,v in dict_params.items():
              PK_IDIVF, PHASE, PN = v
              
              dih.addTorsion(int(a1), int(a2), int(a3), int(a4), PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
              count = count + 1
        
           #generate simulation context       
           simulation = Simulation(modeller.topology, omm_system, integrator)
           simulation.context.setPositions(modeller.positions)
           
           
           dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
           #print(a1,a2,a3,a4,dih.getNumTorsions())
           for i in range(dih.getNumTorsions()):
              particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
              if particle2 == int(a2) and particle3 == int(a3):
                dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 0, 0, 0)
                dih.updateParametersInContext(simulation.context)
              elif particle2 == int(a3) and particle3 == int(a2):
                dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 0, 0, 0)
                dih.updateParametersInContext(simulation.context)
           
           dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
           a = (dih.getNumTorsions() - 1) - count
           b = 0
           for k,v in dict_params.items():
              PK_IDIVF, PHASE, PN = v
              b = b + 1
              print("PK_IDIVF, PHASE, PN",PK_IDIVF, PHASE, PN)
              dih.setTorsionParameters(a+b, particle1, particle2, particle3, particle4, PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
              dih.updateParametersInContext(simulation.context)

           #---------------------------------------
 
           print("\n\n")
           print('Final dih parameters')
           final_dih_params=[]
           for i in range(dih.getNumTorsions()):
              p1,p2,p3,p4,per,phase,k=dih.getTorsionParameters(i)     
              myparams0=[p1,p2,p3,p4,per,phase,k] 
              final_dih_params.append(myparams0)    
           for i,myprm in enumerate(final_dih_params):
               if(i<len(initial_dih_params)):
                  print(initial_dih_params[i],myprm)
               else:
                  print('NEW',myprm)   
              
           print("\n\n")   
           
            
           #we are saving topology, coordinate and pdb files
           tor2wrt="_"+str(a1)+"_"+str(a2)+"_"+str(a3)+"_"+str(a4)
           self.file_head=self.file_head+tor2wrt
           
           parmed_structure = parmed.openmm.load_topology(modeller.topology, omm_system, modeller.positions)
     
       
           parmed_structure.save(self.file_head+'_amber.prmtop', overwrite=True)
           parmed_structure.save(self.file_head+'_amber.inpcrd', overwrite=True)
           parmed_structure.save(self.file_head+'_amber.pdb', overwrite=True)
           parmed_structure.save(self.file_head+'_amber.mol2', overwrite=True)
           
           
           amber_top = os.path.exists(self.file_head+'_amber.prmtop')
           amber_crd = os.path.exists(self.file_head+'_amber.inpcrd')           
           amber_pdb = os.path.exists(self.file_head+'_amber.pdb')   
           amber_mol2 = os.path.exists(self.file_head+'_amber.mol2')   
                      
           if (amber_top == True and amber_crd == True and 
               amber_pdb ==True and amber_mol2==True):
               print("Successfully generated topology...")
               
           else:
               print("ERROR: Check your inputs! ")     
            
           """      
           #amber frcmod
           print("FRCMOD: parmed.load")
           p = parmed.load_file(self.file_head+'_amber.prmtop')
           print("FRCMOD: writeFrcmod")
           parmed.tools.writeFrcmod(p, self.file_head+'_amber.frcmod').execute() 
           print("FRCMOD: DONE")
           #pparams=p.listParms() #???
           """
           
           

     
           #-------------------------------------------------------------------
           """
           parmed_structure.save(self.file_head+'_gromacs.top', overwrite=True)
           parmed_structure.save(self.file_head+'_gromacs.gro', overwrite=True)
           parmed_structure.save(self.file_head+'_gromacs.pdb', overwrite=True)
     
           parmed_structure.save(self.file_head+'_openMM.pdb', overwrite=True)
           with open(self.file_head+'_openMM.xml', 'w') as output:
             output.write(XmlSerializer.serialize(omm_system))
     
           amber_top = os.path.exists(self.file_head+'_amber.prmtop')
           amber_crd = os.path.exists(self.file_head+'_amber.inpcrd')
           amber_pdb = os.path.exists(self.file_head+'_amber.pdb')
           gromacs_top = os.path.exists(self.file_head+'_gromacs.top')
           gromacs_gro = os.path.exists(self.file_head+'_gromacs.gro')
           gromacs_pdb = os.path.exists(self.file_head+'_gromacs.pdb')
           openmm_pdb = os.path.exists(self.file_head+'_openMM.pdb')
           openmm_xml = os.path.exists(self.file_head+'_openMM.xml')
       
           if (amber_top == True and 
               amber_crd == True and 
               amber_pdb == True and 
               gromacs_top == True and 
               gromacs_gro == True and 
               gromacs_pdb == True and 
               openmm_pdb == True and 
               openmm_xml == True):
           
               print("Successfully generated topology! :-)")
           else:
               print("ERROR: Check your inputs! ")

           """
            
              