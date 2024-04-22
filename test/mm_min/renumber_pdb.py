import sys,os
import numpy as np

def read_pdb(inpdb):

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
        f = open(inpdb, "r")    
        for lines in f.readlines():
            if lines.startswith('ATOM') or lines.startswith('HETATM'):   

                    
                line = lines.rstrip('\n')

                type_atm.append(line[0:6].strip()) #ATOM or HETATM
                atomno.append(line[6:11].strip())
                atomname.append(line[12:16].strip())
                altloc.append(line[16].strip())
                residuenames.append(line[17:20].strip())
                chain_id.append(line[21].strip())
                residuenumbers.append(line[22:27].strip())#.split() #[0]
                
                coord = np.array([float(line[30:38]),
                                float(line[38:46]),
                                float(line[46:54])], dtype=np.float64)
                                
                positions=np.vstack([positions, coord])
                symbols.append(line[76:78].strip().upper())  

                           
        f.close()  

        outs=[residuenames,residuenumbers,atomname,symbols,positions,chain_id,type_atm,atomno]
        
        return outs
    
    
def renumber_pdb(inpdb,first_aa):   

        
        pdbformat="{:6s}{:5d} {:^4s}{:1s}{:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}{:6.2f}{:6.2f}           {:<4s}\n"
        #         "{:6s}{:5d} {:^4s}{:1s}{:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}{:6.2f}{:6.2f}          {:>2s}{:2s}"

        _o=read_pdb(inpdb)
        rnames=_o[0]
        rno=_o[1]
        aname=_o[2]
        asymb=_o[3]
        coords=_o[4]
        chain=_o[5]
        atype=_o[6]
        aidx=_o[7]
              
        outpdb=inpdb.split('.')[0]+'_renumbered.pdb'  
             
        fo = open(outpdb, 'w') 
        
        rno_cnt=0
        old_res=1
        old_res_name=first_aa
        
        for i in range(len(rnames)): 

             new_res_number=rno_cnt
             
             current_rno=rno[i]
             current_rname=rnames[i]
             
             
             if(current_rno!=old_res):
                rno_cnt=rno_cnt+1
             elif(current_rno==old_res and current_rname!=old_res_name):   
                rno_cnt=rno_cnt+1
                
             new_res_number=rno_cnt
                                                              
             a=atype[i]        #HETATM/ATOM
             b=int(float(aidx[i]))         #atom no
             c=aname[i]        #atom name
             d=rnames[i]       #residue name
             e=chain[i]               #chain
             f=new_res_number #int(float(rno[i]))     #residue number   
             x=coords[i][0]    #x coordinate
             y=coords[i][1]    #y coordinate
             z=coords[i][2]    #z coordinate
             g=1.0             #
             k=asymb[i]        #element/atomtype
             j=' '             #alternate location or empty space
             h=1.0             #bfactor
      
             fo.write(pdbformat.format(a,b,c,j,d,e,f,j,x,y,z,g,h,k))
      
             old_res=current_rno
             old_res_name=current_rname
             
             
        fo.write('END\n')
               
        
        fo.close() 
        
        os.rename(inpdb,inpdb+'_original')
        os.rename(outpdb,inpdb)


inpdb=sys.argv[1]
first_aa=sys.argv[2]

renumber_pdb(inpdb,first_aa)



