import numpy
import os
from openbabel import pybel
from rdkit import Chem
from pergamonn_utilities.biopython_tools import compute_prot_charge
import numpy as np

def pdb_arrays(atoms):
    '''
      READING ARRAYS IN PDB FILE
      USING ASE LIB
    '''
    a=atoms.arrays['residuenames']   #ASP etc
    b=atoms.arrays['residuenumbers'] #
    c=atoms.arrays['atomtypes']      #H17,CH3, NZ etc         
    d=atoms.get_chemical_symbols()
    e=atoms.arrays['numbers'] #.get_atomic_numbers()
    e=numpy.array(e)
    f=atoms.arrays['positions'] #get_positions()
    g=atoms.arrays['chainid']
    h=atoms.arrays['type_atm'] #ATOM or HETATM
    return a,b,c,d,e,f,g,h
######################################################################################

def write_pdb(atoms,outfile,model=None,lastmodel=True,myarray=None):
   
    if(myarray is None):
       rnames,rno,aname,asymb,anumb,coords,chain,atype=pdb_arrays(atoms)
       bfact=None
    else:
       rnames=myarray[0]
       rno=myarray[1]
       aname=myarray[2]
       asymb=myarray[3]
       anumb=myarray[4]
       coords=myarray[5]
       chain=myarray[6]
       atype=myarray[7]
       bfact=myarray[8]
        
    fo = open(outfile, 'w') 

    if(model is not None):
       w='MODEL     ' + str(model) + '\n'
       fo.write(w)   

    for i in range(len(rnames)):
        a=atype[i]      
        b=str(i+1)      
        c=aname[i]   
        d=''        #altloc      
        e=rnames[i]    
        f=chain[i]      
        g=str(rno[i])              
        hx=coords[i][0] 
        hy=coords[i][1] 
        hz=coords[i][2] 
        j=asymb[i]      
        #if(bfact is None): bf='0.00'
        #else: bf=str('%.2f'%bfact[i]) 
        bf='1.00'


        
        format=('%s%s  %s%s%s%s%s    %8.3f%8.3f%8.3f %s %s           %s  \n')
        if(len(c)==4):
           format=('%s%s %s %s%s%s%s    %8.3f%8.3f%8.3f %s %s           %s  \n')
        fo.write(format %(a.ljust(6),b.rjust(5),c.ljust(4),d,e.ljust(3),f.rjust(2),g.rjust(4),\
                   hx,hy,hz,\
                   '1.00'.rjust(5),bf.rjust(5),\
                   j.ljust(3)))
    
    if(model is not None):
       fo.write('ENDMDL\n')

    if(lastmodel):
       fo.write('END\n')
    
    fo.close()   
    
######################################################################################

def start_dict(in_fnames,add_chg=0,calc_gas=False,
               model_names=['sol','gas'],do_qbc=False):

   binding_dict=dict()
   
   #in_fnames.append([pfile,ligfile])
   for pl in in_fnames:
     protname=pl[0].split('_protein')[0]
     protpdb=pl[1]
     ligsdf=pl[2]

     #read ligands
     mols = list(pybel.readfile('sdf', ligsdf))   
     for i,mol in enumerate(mols):
     
         if(mol.title is not None):
            ligname=mol.title
         else:
            ligname=str(i)   
           
         #complex name   
         #print('_'.join(protname.split('_')[1:]))
         if('_'.join(protname.split('_')[1:])==ligname) : 
            cname= protname#.split('_')[0]#protname
         else: 
            cname=protname+"_"+ligname
            
         lig_chg=float(mol.charge)
         #compute protein charge
         prot_chg=compute_prot_charge(protpdb)+add_chg  

         #compute total charge
         pl_chg=prot_chg+lig_chg

         current_dict=dict()
         current_dict['ligand_name']=ligname #lname

         if(add_chg!=0):
           current_dict['apo_protein_charge']=prot_chg-add_chg
           current_dict['additional_charge']=add_chg
           
         current_dict['protein_charge']=prot_chg
         current_dict['ligand_charge']=lig_chg
            
         binding_dict[cname]=current_dict
      
   return binding_dict      

##################################################################################
def start_box_dict(in_fnames):

   oi_box=dict()

   for pl in in_fnames: 
     protname=pl[0].split('_protein')[0]

     current_dict=dict()
     current_dict['free_residues']=numpy.nan
     current_dict['frozen_atoms']=numpy.nan
     current_dict['free_atoms']=numpy.nan
     oi_box[protname]=current_dict
     
   return oi_box
   
      
     
        



