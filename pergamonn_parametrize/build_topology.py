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
       #print('self.datoms_list',self.datoms_list)
       #print('self.dict_params_list: ', self.dict_params_list)

       bonds=[f for f in omm_system.getForces() if isinstance(f, HarmonicBondForce)][0]
       print("=========================\n")
       print("BONDS:")
       for i in range(bonds.getNumBonds()):
           #print(bonds.getBondParameters(i))
           p1,p2,r_e,dk=bonds.getBondParameters(i)
           print(p1,p2,r_e,dk)
       print('\n')    
       print("=========================\n")
              
       #add new torsions
       dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]

       start_dihs=dih.getNumTorsions()

       for i in range(dih.getNumTorsions()):
           particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
           print('tor0 : ',particle1, particle2, particle3, particle4, periodicity, phase, k)
                         
       count = 0
       for idx,tors in enumerate(self.datoms_list):
           
           dict_params=self.dict_params_list[idx]
           
           a1=tors[0]
           a2=tors[1]
           a3=tors[2]
           a4=tors[3]
           t0=[int(t) for t in tors]
           
           for k,v in dict_params.items():
              PK_IDIVF, PHASE, PN = v
              
              dih.addTorsion(int(a1), int(a2), int(a3), int(a4), PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
              count = count + 1
                   
       #generate simulation context       
       simulation = Simulation(modeller.topology, omm_system, integrator)
       simulation.context.setPositions(modeller.positions)

       #loop over torsions and set old parameters for the 
       #fitted torsions to 0 and get the index of fitted torsions
       dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
       
       for i in range(dih.getNumTorsions()):
           particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
           print('tor1 : ',particle1, particle2, particle3, particle4, periodicity, phase, k)
           
       dict_idx=[]  
       dih_idx=[]  
       alldih=[]

       for i in range(dih.getNumTorsions()):
              particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
              
              curr_tor=[str(t) for t in [particle1, particle2, particle3, particle4]]
              newtor=[str(t) for t in [particle4, particle3, particle2, particle1]]
              
              curr_tor_int=[particle1, particle2, particle3, particle4]

                  
              if((newtor in self.datoms_list and curr_tor not in self.datoms_list)):  
                 dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 0, 0, 0)
                 dih.updateParametersInContext(simulation.context)   
                 
                 particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)   
                 print('tor2-0: ',particle1, particle2, particle3, particle4, periodicity, phase, k)
                 
              elif(curr_tor in self.datoms_list):    
                 
                 if(i<start_dihs):
                    dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 0, 0, 0)
                    dih.updateParametersInContext(simulation.context)
                    particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
                    print('tor2-0: ',particle1, particle2, particle3, particle4, periodicity, phase, k)
                 else:   
                    print('tor2-1: ',particle1, particle2, particle3, particle4, periodicity, phase, k)
                    idx=self.datoms_list.index(curr_tor)
                       
                    if(idx not in dict_idx): 
                          dict_idx.append(idx)

                    dih_idx.append(i)  
                 
              alldih.append(curr_tor)

       #using the indices found above for fitted torsions, update their parameters
       #with the fitted values
       dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]

       a = (dih.getNumTorsions() - 1) - count
       b = 0
       
       print('dict_idx: ',dict_idx)
       for idx in dict_idx:
           tors=[int(t) for t in self.datoms_list[idx]]
           dict_params=self.dict_params_list[idx]
           a1=tors[0]
           a2=tors[1]
           a3=tors[2]
           a4=tors[3]

                                        
           for k,v in dict_params.items():
               PK_IDIVF, PHASE, PN = v
               b = b + 1
               print('in datomlist:',tors,alldih[a+b],a+b,dih_idx)
               dih.setTorsionParameters(a+b, a1,a2,a3,a4, PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
               dih.updateParametersInContext(simulation.context)
         
                  

                     
       #we are saving topology, coordinate and pdb files
       parmed_structure = parmed.openmm.load_topology(modeller.topology, omm_system, modeller.positions)

       parmed_structure.save(self.file_head+'_amber.prmtop', overwrite=True)
       parmed_structure.save(self.file_head+'_amber.inpcrd', overwrite=True)
       parmed_structure.save(self.file_head+'_amber.pdb', overwrite=True)
       
       #amber frcmod
       p = parmed.load_file(self.file_head+'_amber.prmtop',xyz=self.file_head+'_amber.inpcrd')
       #bond_type = parmed.BondType(1.0, 1.0, list=p.bond_types)
       print('parmed bond_type: ',p.bonds)
       #struct.bond_types.append(bond_type)
       #for bond in p.bonds:
            #print(bond)
        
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


