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
     
       # Convert OpenMM System to a ParmEd structure.
       print('self.datoms_list',self.datoms_list)
       print('self.dict_params_list: ', self.dict_params_list)
       #firs we want to add all dihedrals we fitted
       dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
       for i in range(dih.getNumTorsions()):
              particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
              print('before:',particle1, particle2, particle3, particle4, periodicity, phase, k)
       print('-------------\n')  
              
       count = 0
       for idx,tors in enumerate(self.datoms_list):
           
           dict_params=self.dict_params_list[idx]
           
           a1=tors[0]
           a2=tors[1]
           a3=tors[2]
           a4=tors[3]
           #count = 0
           for k,v in dict_params.items():
              PK_IDIVF, PHASE, PN = v
              
              dih.addTorsion(int(a1), int(a2), int(a3), int(a4), PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
              count = count + 1
        
       #generate simulation context       
       simulation = Simulation(modeller.topology, omm_system, integrator)
       simulation.context.setPositions(modeller.positions)

       dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
       for i in range(dih.getNumTorsions()):
           particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
           print('addTorsion:',particle1, particle2, particle3, particle4, periodicity, phase, k)
       print('-------------\n')
           
       for i in range(dih.getNumTorsions()):
              particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
                             
    
              #self.datoms_list [['4', '0', '2', '3'], ['2', '0', '4', '1']]
              #addTorsion: 4 0 2 3 2 0.0 rad -0.6480239879336034 kJ/mol
              #addTorsion: 4 0 2 3 3 0.0 rad -3.4594681418610693 kJ/mol
              #addTorsion: 2 0 4 1 2 0.0 rad -16.983797626859555 kJ/mol
              #addTorsion: 2 0 4 1 3 0.0 rad -1.9388410696012672 kJ/mol

              curr_tor=[str(t) for t in [particle1, particle2, particle3, particle4]]
              newtor=[str(t) for t in [particle4, particle3, particle2, particle1]]
              if(newtor in self.datoms_list and curr_tor not in self.datoms_list):  
                 dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 0, 0, 0)
                 dih.updateParametersInContext(simulation.context)      
                 
              elif(curr_tor in self.datoms_list):    
                 idx=self.datoms_list.index(curr_tor)
                 tors=[int(t) for t in curr_tor]
                 
                 dict_params=self.dict_params_list[idx]
                 a1=tors[0]
                 a2=tors[1]
                 a3=tors[2]
                 a4=tors[3] 
 

        

              particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
              print('updateTorsion:',particle1, particle2, particle3, particle4, periodicity, phase, k)   
                               
       print('-------------\n')    
       
        
       #now we will go through all new dihedrals to 
       #generate parameters  
       dih2update=[]                              
       for idx,tors in enumerate(self.datoms_list):
           dict_params=self.dict_params_list[idx]
           a1=tors[0]
           a2=tors[1]
           a3=tors[2]
           a4=tors[3]

           #print(dict_params,idx,tors)
           dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
           #for i in range(dih.getNumTorsions()):
           #  print('mid2:',particle1, particle2, particle3, particle4, periodicity, phase, k)
             
           #print(a1,a2,a3,a4,dih.getNumTorsions())
           p2update=[]
           for i in range(dih.getNumTorsions()):
              particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
              
              if particle2 == int(a2) and particle3 == int(a3):
                ##in original I do not have the following if
                ##need to check if mirror atoms too!!!! like Cs on a ring
                #if((particle1==int(a1) and particle4==int(a4)) or
                #   (particle1==int(a4) and particle4==int(a1))): 
                dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 0, 0, 0)
                dih.updateParametersInContext(simulation.context)
                  
                if([particle1, particle2, particle3, particle4] not in p2update):
                     p2update.append([particle1, particle2, particle3, particle4])
                  
              elif particle2 == int(a3) and particle3 == int(a2):

                ##in original I do not have the following if
                ##need to check if mirror atoms too!!!! like Cs on a ring
                #if((particle1==int(a1) and particle4==int(a4)) or
                #   (particle1==int(a4) and particle4==int(a1))): 
                   
                dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 0, 0, 0)
                dih.updateParametersInContext(simulation.context)
                  
                if([particle1, particle2, particle3, particle4] not in p2update):
                     p2update.append([particle1, particle2, particle3, particle4])
              
           dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
           #for i in range(dih.getNumTorsions()):
           #  print('mid3:',particle1, particle2, particle3, particle4, periodicity, phase, k)
             
           a = (dih.getNumTorsions() - 1) - count
           b = 0

           for k,v in dict_params.items():
              PK_IDIVF, PHASE, PN = v
              b = b + 1
              print(p2update,k,v)

              for ps in p2update:
                  particle1=ps[0]
                  particle2=ps[1]
                  particle3=ps[2]
                  particle4=ps[3]
                  #print(particle1, particle2, particle3, particle4)
                  dih.setTorsionParameters(a+b, particle1, particle2, particle3, particle4, PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
                  dih.updateParametersInContext(simulation.context)
              #print('----')
           #print("=====")
       #---------------------------------------
       #for i in range(dih.getNumTorsions()):
       #       particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
       #       print('after:',particle1, particle2, particle3, particle4, periodicity, phase, k)
                     
       #we are saving topology, coordinate and pdb files
       parmed_structure = parmed.openmm.load_topology(modeller.topology, omm_system, modeller.positions)
     
       
       parmed_structure.save(self.file_head+'_amber.prmtop', overwrite=True)
       parmed_structure.save(self.file_head+'_amber.inpcrd', overwrite=True)
       parmed_structure.save(self.file_head+'_amber.pdb', overwrite=True)
       
       #amber frcmod
       p = parmed.load_file(self.file_head+'_amber.prmtop')
       parmed.tools.writeFrcmod(p, self.file_head+'_amber.frcmod').execute()
       
       #-------------------------------------------------------------------
     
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


