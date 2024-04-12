import Bio.PDB
import numpy as np 
import os
from openbabel import openbabel
from openbabel import pybel
import sys
import math

class ProtSelect(Bio.PDB.Select):
    def accept_residue(self, res):
        res1 = res.id[0]
        res2 = res.id[0].strip("H_")
        #checking if residues are protein or water
        if res1 != " " and res1 != "W" and res2!="NME" and res2!="ACE":
            return False
        else:
            return True
                          
class LigSelect(Bio.PDB.Select):
    def accept_residue(self, res):
        res1 = res.id[0]
        res2 = res.id[0].strip("H_")
        #ignoring residues that are protein and water
        if res1 != " " and res1 != "W" and res2!="NME" and res2!="ACE":
            return True
        else:
            return False
            
                        
def sep_LP(pdbfile,lfile,pfile,keep_het=None,onlylig=False):

    if(keep_het is not None):
       with open(pdbfile, "r") as f1:
           lines1 = f1.readlines()
       for i,line in enumerate(lines1):
           if(keep_het in line):
              l=line.replace('HETATM','ATOM  ')   
              lines1[i]=l 

       with open('tmp.pdb', "w") as w:
           for line in lines1:
                w.write(line) 
       pdbfile='tmp.pdb'
                   
    pdbcode=pdbfile.rsplit('.', 1)[0]
    
    structure = Bio.PDB.PDBParser().get_structure(pdbcode, pdbfile)
    io = Bio.PDB.PDBIO()
    io.set_structure(structure)
    if(not onlylig):
       io.save(pfile, ProtSelect()) #write protein+waters
    io.save(lfile, LigSelect())  #write only ligand
    
    if os.path.exists('tmp.pdb'): os.remove('tmp.pdb')

def compute_prot_charge(pdbfile):
    #this code computes net charge of a protein (excluding HETATM entries)
    pdbcode=pdbfile.rsplit('.', 1)[0]
    structure = Bio.PDB.PDBParser().get_structure(pdbcode, pdbfile)
    residues=[x for x in structure.get_residues()]
    
    chg=0
    for j,res in enumerate(residues):
        atoms=[x.name for x in res.get_atoms()]
        rname=res.get_resname().strip()
        #check negatives
        if(rname=='ASP' and ('HD1' not in atoms or 'HD2' not in atoms)): chg=chg-1
        if(rname=='GLU' and ('HE1' not in atoms or 'HE2' not in atoms)): chg=chg-1
        #check positives
        if(rname=='HIS' and 'HD1' in atoms and 'HE2' in atoms): 
           chg=chg+1
        #if(rname=='LYS' and 'HZ1' in atoms and 'HZ2' in atoms and 'HZ3' in atoms): chg=chg+1
        if(rname=='LYS'): chg=chg+1
        if(rname=='ARG'): chg=chg+1
        
    return chg   
#################
"""
AFTER THIS PART IS STILL NEED TO BE CHECKED 
IT IS FOR SELECTING PROTEIN RESIDUES WITHIN A CUTOFF
WHEN OPTIMIZING. 
"""
########

def get_lig_contact_dict(dist_matrix,resn,r,ligres) :

    contact_map = dist_matrix <= r
    cdict=dict()
 
    for row,res1 in enumerate(contact_map):
           mres=ligres.get_full_id()[3][1] #ligand residue number
           if(contact_map[row,0]):
              key=str(mres) #key for dict
              cdict.setdefault(key,[])
              cdict[key].append(row) #we are getting indices
           
    return cdict
    
def calc_residue_dist(residue_one, residue_two):

    #we simply compute distances between atoms in residues
    #then find minimum distance between these atoms
    diff_arr=[]
    for atom in residue_one:
        c1=atom.get_coord()
        c1=np.array(c1)
        for atom2 in residue_two:
           c2=atom2.get_coord()
           c2=np.array(c2)
           diff_vector=c1-c2
           diff_arr.append(np.sqrt(np.sum(diff_vector * diff_vector)))

    diff_arr=np.array(diff_arr)
    a=np.min(diff_arr)

    return a

def calc_lig_dist_matrix(chain_one, residlig) :
    """Returns a matrix of distances between residues and ligands"""
    ligatoms=[x.name for x in residlig.get_atoms()]
    answer = np.zeros((len(chain_one), len(residlig))) #, np.float64)
    for row, residue_one in enumerate(chain_one) :
        answer[row, 0] = calc_residue_dist(residue_one, residlig)
    return answer
    
            
def get_lig_contacts(keep_het,pdbcode='ASP', pdbfile='ASP.pdb', cutoff=10):

    structure = Bio.PDB.PDBParser().get_structure(pdbcode, pdbfile)

    #IF NO HETATM
    #resid = [r for r in structure.get_residues() if r.get_id()[0] == " "]
    #IF WE WANT HETATM
    resid = [r for r in structure.get_residues()]

    resnames = [r.get_resname() for r in resid]
    resnames=np.array(resnames)

    resno = [r.get_full_id()[3][1] for r in resid]
    resno =np.array(resno)

    #find ligand residue
    ligno=[]
    ligname=[]
    ligandres=[]
    
    for r in resid:
        if(keep_het is not None):
           if ( r.id[0] != " " and 
                r.id[0] != "W" and 
                r.id[0].strip("H_")!="NME" and 
                r.id[0].strip("H_")!="ACE" and
                r.id[0].strip("H_")!=keep_het):
             
                ligno.append(r.get_full_id()[3][1])
                ligname.append(r.get_full_id()[3][0])
                ligandres.append(r)        
                #print('ligname:',ligname)
        else:
           if ( r.id[0] != " " and 
                r.id[0] != "W" and 
                r.id[0].strip("H_")!="NME" and 
                r.id[0].strip("H_")!="ACE"):
             
                ligno.append(r.get_full_id()[3][1])
                ligname.append(r.get_full_id()[3][0])
                ligandres.append(r)

    res_seq=[]
    res_indx=[]     
    for r in ligandres:             
       dist_matrix = calc_lig_dist_matrix(resid, r)
       cdict = get_lig_contact_dict(dist_matrix,resnames,cutoff,r)

       for k, v in cdict.items():
           res_seq.extend(resno[v])
           res_indx.extend(v)
            
    return res_seq,res_indx,ligno


               









