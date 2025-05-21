import sys,os
import numpy as np 
import collections


global __ATOM_LIST__
__ATOM_LIST__ = ['h',  'he',                                                                                                                                                                                                                                                 
      'li', 'be', 'b',  'c',  'n',  'o',  'f',  'ne',
      'na', 'mg', 'al', 'si', 'p',  's',  'cl', 'ar',
      'k',  'ca', 'sc', 'ti', 'v ', 'cr', 'mn', 'fe', 'co', 'ni', 'cu',
      'zn', 'ga', 'ge', 'as', 'se', 'br', 'kr',
      'rb', 'sr', 'y',  'zr', 'nb', 'mo', 'tc', 'ru', 'rh', 'pd', 'ag',
      'cd', 'in', 'sn', 'sb', 'te', 'i',  'xe',
      'cs', 'ba', 'la', 'ce', 'pr', 'nd', 'pm', 'sm', 'eu', 'gd', 'tb', 'dy',
      'ho', 'er', 'tm', 'yb', 'lu', 'hf', 'ta', 'w',  're', 'os', 'ir', 'pt',
      'au', 'hg', 'tl', 'pb', 'bi', 'po', 'at', 'rn',
      'fr', 'ra', 'ac', 'th', 'pa', 'u',  'np', 'pu']
      
def from_number_to_element(i):
  return __ATOM_LIST__[i-1].capitalize()

def write_pdb(anames,symbols,coords,bfactor=None,file=None,mode='a',
              atype='HETATM',resname='UNL',chain=' ',resnum=1):
   
  pdbformat="{:6s}{:5d} {:>4s}{:1s}{:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}{:6.2f}{:6.2f}           {:<4s}\n"
   
  fo = open(file, mode) 

  for i in range(len(anames)):
    a=atype           #HETATM/ATOM
    b=i               #atom no
    c=anames[i]       #atom name
    d=resname         #residue name
    e=chain           #chain
    f=resnum          #residue number   
    x=coords[i][0]    #x coordinate
    y=coords[i][1]    #y coordinate
    z=coords[i][2]    #z coordinate
    g=1.0             #
    k=symbols[i]      #element/atomtype
    j=' '             #alternate location or empty space
    if(bfactor is not None): h=bfactor[i]   #bfactor
    else: h=1.0   
    #print(pdbformat.format(a,b,c,j,d,e,f,j,x,y,z,g,h,k))
    fo.write(pdbformat.format(a,b,c,j,d,e,f,j,x,y,z,g,h,k))
  
  fo.write('END\n')
  
  fo.close() 
  
def obmol2pdb(mol,molout,bfactor=None):

      anumbers=[atom.atomicnum for atom in mol]
      coords=[a.coords for a in mol.atoms]
      
      names= [ from_number_to_element(i) for i in anumbers]
      name_counter = dict(collections.Counter(names))
      counter = dict(name_counter)
      new_names=[]
      for a in names:
             acount=name_counter[a]
             newid=a+str((acount-counter[a]+1))
             counter[a]=counter[a]-1
             new_names.append(newid)
  
      write_pdb(new_names,names,coords,bfactor=bfactor,file=molout)


def get_pdb_chg(obmol,charges,molout=None):

   if(molout is None):
      mtitle=obmol.title.replace(" ","_")
      molout=mtitle+"_aimnet.pdb" 
      #molout=obmol.title+".pdb" #causing space in pdb name if ligand name has spaces
      if(os.path.exists(molout)): os.remove(molout)
       
   obmol2pdb(obmol,molout,bfactor=charges)
   
   return molout

         



