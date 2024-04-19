import sys
import numpy as np
import Bio.PDB

'''
##############################################################
#class to prepare protein pdb files for amber
#making sure the residue nomenclature is correct

#how to call
from ambertools_ready_prot_pdb_fix import prep_prot_for_amber

fixer=prep_prot_for_amber(pdbin,haveH=True)
pdbout=fixer.fix_pdb()

##############################################################
''' 


class prep_prot_for_amber:

    def __init__(self,inpdb,outpdb=None,disulfs=None,haveH=True,hetmol=None,waters=None):
        self.inpdb = inpdb
        self.outpdb = outpdb
        self.haveH = haveH
        self.disulfs=disulfs
        self.hetmol=hetmol
        self.waters=None
           
        if(outpdb is None):
           self.outpdb=inpdb.split('.')[0]+"_fixed.pdb"

        self.correct_rnames=None
        
    
    #make sure residue nomenclature is correct for ASP,GLU and HIS
    #later we need to make sure about CYS with disulfide
    def correct_resnames(self):

        pdbcode=self.inpdb.split('.')[0]
        structure = Bio.PDB.PDBParser().get_structure(pdbcode, self.inpdb)
        residues=[x for x in structure.get_residues()]
        self.correct_rnames=[]
        
        for j,res in enumerate(residues):
            atoms=[x.name for x in res.get_atoms()]
            rname=res.get_resname().strip()
            for atom in res:
                a_rno=int(atom.get_full_id()[3][1])
     
                if(rname=='ASP'):
                   if( ('HD1' in atoms and 'HD2' not in atoms) or 
                       ('HD2' in atoms and 'HD1' not in atoms)):                   
                          self.correct_rnames.append('ASH')                                          
                   elif ('HD1' not in atoms or 'HD2' not in atoms):
                          self.correct_rnames.append('ASP')                                  
                elif(rname=='GLU'):
                   if( ('HE1' in atoms and 'HE2' not in atoms) or 
                       ('HE2' in atoms and 'HE1' not in atoms)):                   
                          self.correct_rnames.append('GLH')                      
                   elif('HE1' not in atoms or 'HE2' not in atoms):
                          self.correct_rnames.append('GLU')                                                   
                elif(rname=='HIS'):
                    if('HD1' in atoms and 'HE2' in atoms): 
                       self.correct_rnames.append('HIP')                   
                    if('HD1' in atoms and 'HE2' not in atoms): 
                       self.correct_rnames.append('HID')                   
                    if('HD1' not in atoms and 'HE2' in atoms): 
                       self.correct_rnames.append('HIE')                                    

                elif(rname=='CYS'):
                   if(self.disulfs is not None):
                       if(a_rno in self.disulfs):
                          #print(j,a_rno)
                          self.correct_rnames.append('CYX')  
                       else:
                          self.correct_rnames.append('CYS')  
                   else:
                       self.correct_rnames.append('CYS')  
                       
                else:
                    self.correct_rnames.append(rname)
                       
    def read_pdb(self):

        type_atm=[]
        atomno=[]
        atomname=[]
        altloc=[]
        residuenames=[]
        chain_id=[]
        residuenumbers=[]
        symbols=[]
        positions=np.empty((0,3),float)
        ligname=None
        f = open(self.inpdb, "r")    
        for lines in f.readlines():
            #if lines.startswith('ATOM') or lines.startswith('HETATM'):   
            cline=lines.split()[0].strip() 
            #if lines.startswith('ATOM'):  
            if(cline=='ATOM'):
                    
                line = lines.rstrip('\n')

                type_atm.append(line[0:6].strip()) #ATOM or HETATM
                atomno.append(line[6:11].strip())
                atomname.append(line[12:16].strip())
                altloc.append(line[16].strip())
                residuenames.append(line[17:20].strip())
                chain_id.append(line[21].strip())
                residuenumbers.append(line[22:26].strip())#.split() #[0]
                
                coord = np.array([float(line[30:38]),
                                float(line[38:46]),
                                float(line[46:54])], dtype=np.float64)
                                
                positions=np.vstack([positions, coord])
                symbols.append(line[76:78].strip().upper())  
                
                """
                if(lines.startswith('HETATM') and line[17:20].strip()!='HOH'):
                   if(self.hetmol is not None): 
                       if(line[17:20].strip()!=self.hetmol): ligname=line[17:20].strip()
                   else: ligname=line[17:20].strip()    
                """
                           
        f.close()  
        
        #outs=[residuenames,residuenumbers,atomname,symbols,positions,chain_id,type_atm,atomno,ligname]
        outs=[residuenames,residuenumbers,atomname,symbols,positions,chain_id,type_atm,atomno]
        
        return outs
    
    
    def fix_pdb(self):   

        
        pdbformat="{:6s}{:5d} {:>4s}{:1s}{:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}{:6.2f}{:6.2f}           {:<4s}\n"
        
        if(self.haveH):
           self.correct_resnames()
           
        _o=self.read_pdb()
        rnames=_o[0]
        rno=_o[1]
        aname=_o[2]
        asymb=_o[3]
        coords=_o[4]
        chain=_o[5]
        atype=_o[6]
        aidx=_o[7]
        #ligname=_o[8]
        
        for i,r in enumerate(self.correct_rnames):
            if((r=='HIE' or r=='HID' or r=='HIP') and rnames[i]!='HIS'): 
               print('problem HIS-%s'%(rno[i]))
               return
            elif((r=='ASP' or r=='ASH') and rnames[i]!='ASP'): 
               print('problem ASP-%s'%(rno[i]))  
               return        
            elif((r=='GLU' or r=='GLH') and rnames[i]!='GLU'): 
               print('problem GLU-%s %s %s %d'%(rno[i],r,rnames[i],i))  
               return  
            elif((r=='CYS' or r=='CYX') and rnames[i]!='CYS'): 
               print('problem CYS-%s %s %s %d'%(rno[i],r,rnames[i],i))  
               return  
                       
        if(self.haveH):       
           rnames=self.correct_rnames  
               
        fo = open(self.outpdb, 'w') 
        
        for i in range(len(rno)): 
         
           if((rnames[i]!='ACE' and rnames[i]!='NME') and
              (aname[i]=='H1' or aname[i]=='H2' or aname[i]!='HXT') 
              and (atype[i]!='HETATM' or rnames[i]=='HOH')):

             #print(i,rnames[i])                                              
             a=atype[i]        #HETATM/ATOM
             b=int(float(aidx[i]))         #atom no
             c=aname[i]        #atom name
             d=rnames[i]       #residue name
             e=chain[i]               #chain
             f=int(float(rno[i]))     #residue number   
             x=coords[i][0]    #x coordinate
             y=coords[i][1]    #y coordinate
             z=coords[i][2]    #z coordinate
             g=1.0             #
             k=asymb[i]        #element/atomtype
             j=' '             #alternate location or empty space
             h=1.0             #bfactor
      
             fo.write(pdbformat.format(a,b,c,j,d,e,f,j,x,y,z,g,h,k))
      
        fo.write('END\n')
               
        
        fo.close() 

        #if(ligname=='UNK' or ligname=='UNL'): ligname='LIG'
        #return self.outpdb
        #return ligname


