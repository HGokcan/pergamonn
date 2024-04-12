import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from IPython.display import SVG,Image

from rdkit import Chem
from rdkit.Chem import AllChem,RemoveHs
from rdkit.Chem import PandasTools
from rdkit.Chem import rdDepictor
from rdkit.Chem import rdDistGeom
from rdkit.Chem.Draw import IPythonConsole
from IPython.display import SVG
from IPython.display import display
from IPython.display import Image

from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

from molecule_slide_generator import *

import nglview as nv


import pandas as pd
import json
from copy import copy, deepcopy
import sys

def get_slide_png(rdkitmols,
                  selected_mols,
                  selected_ener,
                  converge_list,
                  conformer_numbers,
                  fmax_vals=None,
                  ener_upper=50,
                  ener_lower=-0.1, 
                  in_ncols=None,                
                  pngout='2d_molecules.png'):
                  
     mol2plot=[]
   
     all_props=[]
   
     for i,lname in enumerate(selected_mols):
       for mol in rdkitmols:
          if(mol is not None):
               if(mol.GetProp('_Name')==lname): 
                   AllChem.Compute2DCoords(mol)
                   
                   e="Estrain = "+str(f"{selected_ener[i]:3.2f}")
                   cv="Converged = "+str(converge_list[i])
                   nc="Nconformers = "+str(conformer_numbers[i])
                   if(fmax_vals is not None):
                      fmax="final_fmax = "+str(f"{fmax_vals[i]:3.5f}")
                      
                   if(not converge_list[i]): color1='#f2052d'
                   else: color1='#030002'     
    
                   color2='#030002'
                   if(selected_ener[i]>=ener_upper): color2='#017e91'
                   elif(selected_ener[i]<ener_lower): color2='#7c05f2'  
                     
                   if(fmax_vals is None):  
                      props = [TextProperty('Name', mol.GetProp('_Name')),
                               TextProperty('Nconformer', nc),
                               TextProperty('Converged', cv, color=color1),
                               TextProperty('Estrain', e, color=color2)]


                   else:  
                      props = [TextProperty('Name', mol.GetProp('_Name')),
                               TextProperty('Nconformer', nc),
                               TextProperty('Converged', cv, color=color1),
                               TextProperty('Final_fmax', fmax, color=color1),
                               TextProperty('Estrain', e, color=color2)]
                                                  
                   all_props.append(props)
       
                   mol2plot.append(mol)
   
     # Generate the slide
     #https://github.com/kienerj/molecule-slide-generator/tree/master
   
     if(len(selected_mols)<3): ncols=1
     else: 
        if(in_ncols is not None): ncols=in_ncols
        else: ncols=3

     nrows=int(len(selected_mols) / ncols) + (len(selected_mols) % ncols > 0)

     if(nrows==0):nrows=1
 
     slideh=300*nrows
     slidew=300*ncols
     
     if(fmax_vals is None): nprops=4
     else: nprops=5
     
     sg = SlideGenerator(mols_per_row=ncols, rows=nrows,
                         font_size=16, font='/Library/Fonts/Palatino_Linotype_Bold.ttf',
                         number_of_properties=nprops, 
                         slide_width=slidew, slide_height=slideh)

                               
     png = sg.generate_slide(mol2plot, all_props, pngout)



        
class strain_loader(object):
   def __init__(self):
 
       self.ligids=None
       self.charge=None    
       self.Eglob=None
       self.Ebound=None    
       self.Estrain_hartree=None
       self.Estrain_kcal=None  
       self.global_omega_idx=None 
       self.bound_min_converged=None  
       self.global_min_converged=None 
       self.global_fmax=None 
       self.bound_fmax=None
       
       self.nconfs=None 
       self.formula=None 
       self.inchikey=None 
       self.smiles=None
       self.Nheavy=None 
       self.aromatic_prop=None 
       self.molWt=None 
       self.NPR1=None 
       self.NPR2=None 
       self.Naromatic_rings=None 
       self.Naliphatic_rings=None 
       self.Nacceptor=None 
       self.Ndonor=None 
       self.Nsingleb=None 
       self.Ndoubleb=None  
       self.Ntripleb=None  
       self.Naromaticb=None 

       self.constrained_dih=None
       self.constrained_dih_values=None
       self.constrain_epslion=ligdictNone       
          
   def print_vars(self):   

      print('AVAILABLE VARIABLES IN RESULTS LOADER (results_loader)\n')
      print('%-25s : %-50s'%('ligids','Ligand names')) 
      print('%-25s : %-50s'%('charge','Charges')) 
      print('%-25s : %-50s'%('Eglob','Computed energies of global minima conformers ')) 
      print('%-25s : %-50s'%('Ebound','Computed energies of bound conformers ')) 
      print('%-25s : %-50s'%('Estrain_hartree','Strain energies in hartrees'))
      print('%-25s : %-50s'%('Estrain_kcal','Strain energies in kcal/mol computed with NNP')) 
      print('%-25s : %-50s'%('global_omega_idx','index of omega conformer that is global min')) 
      print('%-25s : %-50s'%('bound_min_converged','resrain minimization converged or not')) 
      print('%-25s : %-50s'%('global_min_converged','global minimization converged or not'))
      print('%-25s : %-50s'%('bound_fmax','final fmax of bound conformer in eV/A')) 
      print('%-25s : %-50s'%('global_fmax','final fmax of global conformer in eV/A'))
      print('%-25s : %-50s'%('nconfs','number of generated conformers for global minima search'))
      print('%-25s : %-50s'%('formula','chemical formula'))
      print('%-25s : %-50s'%('inchikey','InchiKey generated with RDKit'))
      print('%-25s : %-50s'%('smiles','smiles'))
      print('%-25s : %-50s'%('Nheavy','Number of heavy atoms'))
      print('%-25s : %-50s'%('aromatic_prop','aromatic proportion (Narom/Nheavy)'))
      print('%-25s : %-50s'%('molWt','molecular weight')) 
      print('%-25s : %-50s'%('NPR1','Normalized principal moments ratio 1'))
      print('%-25s : %-50s'%('NPR2','Normalized principal moments ratio 2'))      
      print('%-25s : %-50s'%('Naromatic_rings','Number of aromatic rings'))
      print('%-25s : %-50s'%('Naliphatic_rings','Number of aliphatic rings'))
      print('%-25s : %-50s'%('Nacceptor','Number of acceptors'))
      print('%-25s : %-50s'%('Ndonors','Number of donors'))
      print('%-25s : %-50s'%('Nsingleb','Number of single bonds'))
      print('%-25s : %-50s'%('Ndoubleb','Number of double bonds'))
      print('%-25s : %-50s'%('Ntripleb','Number of triple bonds'))
      print('%-25s : %-50s'%('Naromaticb','Number of aromatic bonds'))
      print('%-25s : %-50s'%('constrained_dih','arom indexes of constrained dihedrals'))
      print('%-25s : %-50s'%('constrained_dih_values','values of constrained dihedrals'))
      print('%-25s : %-50s'%('constrain_epslion','epsilon value (ase) for constrains'))

            
   def load(self,inpath=None,silent=False):

       straindict=pd.read_json(inpath).T
       ligdict=pd.DataFrame.from_dict(straindict)

       self.ligids=np.array(list(ligdict.index))
       
       self.charge=ligdict['charge']       
       
       self.Eglob=ligdict['global_energy_hartree']
       self.Ebound=ligdict['bound_energy_hartree']  
            
       self.Estrain_hartree=ligdict['strain_energy']
       self.Estrain_kcal=ligdict['strain_energy_kcal']   
       
       self.global_omega_idx=ligdict['omega_conf_index']
         
       self.bound_min_converged=ligdict['constrained_min_success']  
       self.global_min_converged=ligdict['global_min_success']
       
       self.global_fmax=ligdict['global_final_fmax_eV/A']
       self.bound_fmax=ligdict['bound_final_fmax_eV/A']

       self.inchikey=ligdict['inchikey']
       self.formula=ligdict['Formula']
       self.smiles=ligdict['smiles']
       
       self.nconfs=ligdict['N_conformers']
       self.Nheavy=ligdict['Nheavy']
       self.Nrotatable=ligdict['Nrotatable'] 
       
       self.aromatic_prop=ligdict['aromatic_prop']
       self.Naromatic_rings=ligdict['Naromatic_rings']
       self.Naliphatic_rings=ligdict['Naliphatic_rings']
       self.Naliphatic_carbocycles=ligdict['Naliphatic_carbocycles']       
       self.Naliphatic_heterocycles=ligdict['Naliphatic_heterocycles'] 
              
       self.NPR1=ligdict['NPR1']
       self.NPR2=ligdict['NPR2']

       
       self.Nacceptor=ligdict['Nacceptor']
       self.Ndonor=ligdict['Ndonor']
       self.Nsingleb=ligdict['Nsingle_bonds']
       self.Ndoubleb=ligdict['Ndouble_bonds'] 
       self.Ntripleb=ligdict['Ntriple_bonds'] 
       self.Naromaticb=ligdict['Naromatic_bonds']

       self.molWt=ligdict['molWt']  
       
       self.constrained_dih=ligdict['constrained_dih']
       self.constrained_dih_values=ligdict['constrained_dih_values']
       self.constrain_epslion=ligdict['constrain_epslion']
             
       if(not silent):
          self.print_vars()


   def plot_simple_his(self,val2plot,val2plot_label,
                       val2plot_threshold=None,
                       figname=None,
                       nbins=250,dpi=150,savefig=False,
                       c1='#ffbf80',c2='#ff99ff',c3='#ff9999',c4='#99ff33'):    
   
       V=np.array(val2plot)  
       if(val2plot_threshold is not None):
          V1=[]
          V2=[]
          for val in V:
              if(val<val2plot_threshold):
                 V1.append(val) 
                 if(val2plot_label is not None):
                     prop_l1=val2plot_label+"<"+str(val2plot_threshold)
                 else:
                     prop_l1="property<"+str(val2plot_threshold)
                   
              else:
                 V2.append(val) 
                 if(val2plot_label is not None):
                     prop_l2=val2plot_label+">="+str(val2plot_threshold)
                 else:
                     prop_l2="property>="+str(val2plot_threshold)
                   

       plt.rcParams['xtick.labelsize'] = 12
       plt.rcParams['ytick.labelsize'] = 12
       plt.rcParams['font.family'] = 'serif'
       plt.rcParams['axes.labelsize'] = 12
       plt.rcParams['figure.dpi'] = dpi
       cm = plt.colormaps['coolwarm_r'] 
       
       if(val2plot_threshold is None):
          plt.rcParams['figure.figsize'] = [3,3]
          fig, ax = plt.subplots(constrained_layout=True) 
     
          n,bins,patches=plt.hist(np.array(V),density=False,bins=nbins,
                                  label=val2plot_label,
                                  histtype='stepfilled',color=c1,alpha=0.3)
   
          mn, mx = plt.xlim()
          plt.xlim(math.floor(min(V)), math.ceil(max(V)))
          ticks=np.arange(math.floor(min(V)), math.ceil(max(V)), step=2) 
          plt.xticks([round(x) for x in ticks])
        
          plt.xlabel(val2plot_label)
          plt.ylabel('Count')
          plt.tight_layout
                 
       else:
         
          
          plt.rcParams['figure.figsize'] = [3,3]
          fig, ax1 = plt.subplots(constrained_layout=True)

          if(len(V1)<len(V2)): 
              ax1.hist(np.array(V2),bins=nbins,alpha=0.4,color=c1,label=prop_l2)
              ax1.hist(np.array(V1),bins=nbins,alpha=0.6,color=c3,label=prop_l1)
          else: 
              ax1.hist(np.array(V1),bins=nbins,alpha=0.4,color=c3,label=prop_l1)
              ax1.hist(np.array(V2),bins=nbins,alpha=0.6,color=c1,label=prop_l2)

          
          ax1.legend(loc='upper center', bbox_to_anchor=(0.5, 1.35),
                     fancybox=True, shadow=True,fontsize=8)

          plt.xlabel(val2plot_label)
          plt.ylabel('Count')
          plt.tight_layout


       if(savefig):
           plt.savefig(figname,dpi=dpi,bbox_inches='tight',pad_inches = 0.1) 
           
           
                              
   def plot_estrain_hist(self,energy=None,
                         prop2plot=None,prop2plot_threshold=None,prop_label=None,
                         from_pose=False,figname=None,
                         nbins=250,dpi=150,savefig=False,
                         c1='#ffbf80',c2='#ff99ff',c3='#ff9999',c4='#99ff33'):


       if(energy is None):
          E=self.Estrain_kcal 
       else:
          E=energy
        
       E=np.array(E)              
       if(len(E)==0):
          print('There is no energy value.')
          return

       if(prop2plot is not None and len(E)!=len(prop2plot)):
            print('Size mismatch between Estrain and prop2plot input')     
            return
        
       if(prop2plot is not None):
          Eprop1=[]
          Eprop2=[]   
          Eprop3=[]
          Eprop4=[]
          
          if(len(prop2plot_threshold)==1):
             prop2plot_threshold_1=prop2plot_threshold[0]
             
          elif(len(prop2plot_threshold)==2):
             prop2plot_threshold_1=prop2plot_threshold[0]
             prop2plot_threshold_2=prop2plot_threshold[1]

          elif(len(prop2plot_threshold)==3):
             prop2plot_threshold_1=prop2plot_threshold[0]
             prop2plot_threshold_2=prop2plot_threshold[1]
             prop2plot_threshold_3=prop2plot_threshold[2]
                                      
          for i,s in enumerate(prop2plot):
          
            if(float(s)>=prop2plot_threshold_1): 
               Eprop1.append(E[i])
               if(prop_label is not None):
                   prop_l1=prop_label[0]
               else:
                   prop_l1="property>="+str(prop2plot_threshold_1)  
                   
            elif(prop2plot_threshold_1>float(s)>=prop2plot_threshold_2): 
               Eprop2.append(E[i]) 
               if(prop_label is not None):
                   prop_l2=prop_label[1]
               else:
                   prop_l2=str(prop2plot_threshold_2)+"=<property<"+str(prop2plot_threshold_1)  
 

            if(len(prop_label)==3):
               if(float(s)<prop2plot_threshold_2):
                  Eprop3.append(E[i]) 
                  if(prop_label is not None):
                      prop_l3=prop_label[2]
                  else:
                      prop_l3="property<"+str(prop2plot_threshold_2)                              
                          
       print('Number of strain energy terms used for plot: %-d\n'%(len(E)))
              
       
       plt.rcParams['xtick.labelsize'] = 12
       plt.rcParams['ytick.labelsize'] = 12
       plt.rcParams['font.family'] = 'serif'
       plt.rcParams['axes.labelsize'] = 12
       plt.rcParams['figure.dpi'] = dpi
       cm = plt.colormaps['coolwarm_r'] 

       if(prop2plot is None):
          plt.rcParams['figure.figsize'] = [3,3]
          fig, ax = plt.subplots(constrained_layout=True) 
     
          n,bins,patches=plt.hist(np.array(E),density=False,bins=nbins,
                                  label="Estrain",histtype='stepfilled',color=c1,alpha=0.3)
   
          mn, mx = plt.xlim()
          plt.xlim(math.floor(min(E)), math.ceil(max(E)))
          ticks=np.arange(math.floor(min(E)), math.ceil(max(E)), step=10) 
          plt.xticks([round(x) for x in ticks])
        
          plt.xlabel('Estrain (kcal/mol)')
          plt.ylabel('Count')
          plt.tight_layout

       else:
         
          
          plt.rcParams['figure.figsize'] = [3,3]
          fig, ax1 = plt.subplots(constrained_layout=True)

          #get order
          len1=len(Eprop1)
          len2=len(Eprop2)
          len3=len(Eprop3)
          len4=len(Eprop4)
          lenvals=[len1,len2,len3,len4]
          sort_i=np.argsort(lenvals)
          
          lbvals=[prop_l1,prop_l2]
          if(len(prop_label)==3):
             lbvals.append(prop_l3)
             lbvals.append('prop4')
          elif(len(prop_label)==4):lbvals.append(prop_l4)
          else:lbvals.extend(['prop3','prop4'])
      
          Evals=[Eprop1,Eprop2,Eprop3,Eprop4]
          
          
          E2plot=[Evals[ii] for ii in sort_i]
          lbvals2plot=[lbvals[ii] for ii in sort_i]
          
          ax1.hist(np.array(E2plot[-1]),bins=nbins,alpha=0.5,color=c3,label=lbvals2plot[-1])
          ax1.hist(np.array(E2plot[-2]),bins=nbins,alpha=0.5,color=c1,label=lbvals2plot[-2])
          
          if(len(prop_label)==3):
             ax1.hist(np.array(E2plot[-3]),bins=nbins,alpha=0.5,color=c4,label=lbvals2plot[-3])
          if(len(prop_label)==4):
             ax1.hist(np.array(E2plot[-4]),bins=nbins,alpha=0.5,color=c2,label=lbvals2plot[-4])
             
                          
          """
          if(len(Eprop1)<len(Eprop2)): 
              ax1.hist(np.array(Eprop2),bins=nbins,alpha=0.4,color=c1,label=prop_l2)
              ax1.hist(np.array(Eprop1),bins=nbins,alpha=0.6,color=c3,label=prop_l1)
              if(len(prop_label)==3):
                 ax1.hist(np.array(Eprop3),bins=nbins,alpha=0.6,color=c4,label=prop_l3)
          else: 
              ax1.hist(np.array(Eprop1),bins=nbins,alpha=0.4,color=c3,label=prop_l1)
              ax1.hist(np.array(Eprop2),bins=nbins,alpha=0.6,color=c1,label=prop_l2)

              if(len(prop_label)==3):
                 ax1.hist(np.array(Eprop3),bins=nbins,alpha=0.6,color=c4,label=prop_l3)
          """
                          
          ax1.legend(loc='upper center', bbox_to_anchor=(0.5, 1.35),
                     fancybox=True, shadow=True,fontsize=8)

          plt.xlabel('Estrain (kcal/mol)')
          plt.ylabel('Count')
          plt.tight_layout


       if(savefig):
           plt.savefig(figname,dpi=dpi,bbox_inches='tight',pad_inches = 0.1) 

   ################################################################################
                          
   def plot_estrain_charge(self,energy=None,charges=None,from_pose=False,
                           figname=None,nbins=250,dpi=150,savefig=False,
                           c1='#ffbf80',c2='#ff99ff',c3='#ff9999',c4='#99ff33'):  
       #
       if energy is None:
          E=self.Estrain_kcal 
       else:
          E=energy
          
       if(charges is None):
          charges=self.charge  
     
       E=np.array(E)
       charges=np.array(charges)
       if(len(E)!=len(charges)):
          print('Size mismatch.')
          print('Size of energy is %d & size of charges is %d'%(len(energy),len(charges)))
          return
       if(len(E)==0 and len(charges)==0):
          print('Energy and charges are empty.')
          return
                                 
        
       E_positive=[]
       E_negative=[]
       E_neutral=[]
       E_charged=[]
        
       for i,s in enumerate(charges): 
           if(float(s)>0):
              E_positive.append(E[i])
              E_charged.append(E[i])
           elif(float(s)<0):
              E_negative.append(E[i])
              E_charged.append(E[i]) 
           else:
              E_neutral.append(E[i])  
              
                          
       plt.rcParams['xtick.labelsize'] = 12
       plt.rcParams['ytick.labelsize'] = 12
       plt.rcParams['font.family'] = 'serif'
       plt.rcParams['axes.labelsize'] = 12
       plt.rcParams['figure.dpi'] = dpi
       cm = plt.colormaps['coolwarm_r']    
       
       
       print('Number of strain energy terms used for plot: %-d\n'%(len(E)))
       if(len(E_charged)>0):
          plt.rcParams['figure.figsize'] = [6,3]
          fig, (ax1, ax2) = plt.subplots(1, 2,constrained_layout=True)


          l1='charge=0'
          l2='charge<0'
          l3='charge>0'
          
          #lengths-colors
          n0=len(E_neutral)
          nneg=len(E_negative)
          npos=len(E_positive)
          
          nlist=np.array([n0,nneg,npos])
          e2plot=[E_neutral,E_negative,E_positive]
          labels=[l1,l2,l3]
          
          imin=np.argmin(nlist)
          imax=np.argmax(nlist)
          imid=[i for i in range(3) if (i!=imin and i!=imax)][0]
          
          incols=[c3,c2,c1]
          #print('colors:',incols[imax],incols[imin],c2,c3,c1)
          ax1.hist(np.array(e2plot[imax]),bins=nbins,alpha=0.6, color=incols[imax],label=labels[imax])
          ax1.hist(np.array(e2plot[imid]),bins=nbins,alpha=0.4, color=incols[imid],label=labels[imid])
          ax1.hist(np.array(e2plot[imin]),bins=nbins,alpha=0.4, color=incols[imin],label=labels[imin])
          

          #ax1.hist(np.array(E_neutral),bins=nbins,alpha=0.5,color=c3,label='charge=0')
          #ax1.hist(np.array(E_negative),bins=nbins,alpha=0.5,color=c2,label='charge<0')
          #ax1.hist(np.array(E_positive),bins=nbins,alpha=0.5,color=c1,label='charge>0')
          
          ax1.legend(loc='upper center', bbox_to_anchor=(0.5, 1.35),
                     fancybox=True, shadow=True,fontsize=8)

          ax2.hist(np.array(E_charged),bins=nbins,alpha=0.5,color=c1,label='charged')          
          ax2.hist(np.array(E_neutral),bins=nbins,alpha=0.5,color=c3,label='neutral')  

          ax2.legend(loc='upper center', bbox_to_anchor=(0.5, 1.25),
                     fancybox=True, shadow=True,fontsize=8)

  
          ax1.set_xlabel('NNP Estrain (kcal/mol)')
          ax2.set_xlabel('NNP Estrain (kcal/mol)') 

          ax1.set_ylabel('Count')
          ax2.set_ylabel('Count')
          
          plt.tight_layout
            
       else:
          plt.rcParams['figure.figsize'] = [3,3]
          fig, ax2 = plt.subplots(constrained_layout=True)

          #ax2.hist(np.array(E_charged),bins=nbins,alpha=0.5,color=c4,label='charged')
          ax2.hist(np.array(E_neutral),bins=nbins,alpha=0.5,color=c3,label='neutral')
          ax2.legend(loc='upper center', bbox_to_anchor=(0.5, 1.25),
                     fancybox=True, shadow=True,fontsize=8)

          ax2.set_xlabel('Estrain (kcal/mol)')
          ax2.set_ylabel('Count')
          
          plt.tight_layout
            
       if(savefig):
             plt.savefig(figname,dpi=dpi,bbox_inches='tight',pad_inches = 0.1)   

   ################################################################################
                           
   def plot_estrain_aromatic(self,energy=None,aromP=None,
                             threshold=None,from_pose=False,
                             figname=None,nbins=250,dpi=150,savefig=False,
                             c1='#ffbf80',c2='#ff99ff',c3='#ff9999',c4='#99ff33'):  

       colors=['#ffbf80','#f7579c','#cfc102','#4b77fa','#43e060','#99004d']
       
       if energy is None:
          E=self.Estrain_kcal 
       else:
          E=energy
               
       E=np.array(E)      
                           
       if(aromP is None):
          aromP=self.aromatic_prop[np.array(idx)]  
     
       if(len(E)!=len(aromP)):
          print('Size mismatch.')
          print('Size of energy is %d & size of aromatic proportions is %d'%(len(energy),len(aromP)))
          return
       if(len(E)==0 and len(aromP)==0):
          print('Energy and aromatic proportions  are empty.')
          return

       E_arom_high=[]
       E_arom_low=[]
       E_not_arom=[]
       E_isarom=[]
        

       for i,s in enumerate(aromP):
           if(float(s)>0): E_isarom.append(E[i])
           else: E_not_arom.append(E[i]) 
              
           if(threshold is not None):      
              if(float(s)>=threshold): E_arom_high.append(E[i])
              elif(0<float(s)<threshold):E_arom_low.append(E[i])

       #print(threshold,len(E_arom_high),len(E_arom_low),len(E_not_arom),len(E_isarom))     
                               
       plt.rcParams['xtick.labelsize'] = 12
       plt.rcParams['ytick.labelsize'] = 12
       plt.rcParams['font.family'] = 'serif'
       plt.rcParams['axes.labelsize'] = 12
       plt.rcParams['figure.dpi'] = dpi
       cm = plt.colormaps['coolwarm_r']   
          
       print('Number of strain energy terms used for plot: %-d\n'%(len(E)))
       
       if(threshold is  None):
          plt.rcParams['figure.figsize'] = [3,3]
          fig, ax2 = plt.subplots(constrained_layout=True)
          if(len(E_isarom)>0): 
             ax2.hist(np.array(E_isarom),bins=nbins,alpha=0.5,color=c3,label='aromatic')
          if(len(E_not_arom)>0):
             ax2.hist(np.array(E_not_arom),bins=nbins,alpha=0.5,color=c1,label='not aromatic')
              
          ax2.legend(loc='upper center', bbox_to_anchor=(0.5, 1.25),
                     fancybox=True, shadow=True,fontsize=8)
                     
          
          ax2.set_xlabel('Estrain (kcal/mol)')
          ax2.set_ylabel('Count')
          
                                 
       else:
          plt.rcParams['figure.figsize'] = [3,3]
          fig, ax1 = plt.subplots(constrained_layout=True)
        
          l1=r'aromatic proportion$\geq$'+str(threshold)
          l2=str(threshold)+'>aromatic proportion>0'
          l3='not aromatic'
          
          #lengths-colors
          nhigh=len(E_arom_high)
          nlow=len(E_arom_low)
          nnon=len(E_not_arom)
          
          nlist=np.array([nhigh,nlow,nnon])
          e2plot=[E_arom_high,E_arom_low,E_not_arom]
          labels=[l1,l2,l3]
          
          imin=np.argmin(nlist)
          imax=np.argmax(nlist)
          imid=[i for i in range(3) if (i!=imin and i!=imax)][0]
          
          incols=[c2,c3,c1]
          
          ax1.hist(np.array(e2plot[imax]),bins=nbins,alpha=0.6, color=incols[imax],label=labels[imax])
          ax1.hist(np.array(e2plot[imid]),bins=nbins,alpha=0.4, color=incols[imid],label=labels[imid])
          ax1.hist(np.array(e2plot[imin]),bins=nbins,alpha=0.4, color=incols[imin],label=labels[imin])
                    
          #ax1.hist(np.array(E_arom_high),bins=nbins,alpha=0.5, color=c1,label=l1)
          #ax1.hist(np.array(E_arom_low),bins=nbins,alpha=0.5, color=c2, label=l2)
          #ax1.hist(np.array(E_not_arom),bins=nbins,alpha=0.5, color=c3, label='not aromatic')
          
          ax1.legend(loc='upper center', bbox_to_anchor=(0.5, 1.35),
                     fancybox=True, shadow=True,fontsize=8)
          ax1.set_xlabel('Estrain (kcal/mol)')
          ax1.set_ylabel('Count')
    
       if(savefig):
          plt.savefig(figname,dpi=dpi,bbox_inches='tight',pad_inches = 0.1)   

   ################################################################################
                          
   def plot_estrain_npr(self,energy=None,NPR1=None,NPR2=None,from_pose=False,
                        figname=None,dpi=150,savefig=False,
                        colormap='magma',reverse=False):  
 
       if energy is None:
          E,idx=self.get_ener_vals(frompose=from_pose)  
       else:
          E=energy
          
       if(NPR1 is None):
          NPR1=self.NPR1[np.array(idx)]  

       if(NPR2 is None):
          NPR2=self.NPR2[np.array(idx)]  
          
               
       if( (len(E)!=len(NPR1)) or (len(E)!=len(NPR2))):
          print('Size mismatch.')
          print('Size of energy is %d'%(len(energy)))
          print('Size of NPR1 is %d'%(len(NPR1)))
          print('Size of NPR2 is %d'%(len(NPR2)))
          return
       if( len(E)==0 and len(NPR1)==0 and len(NPR3)==0):
          print('Energy, NPR1 and NPR2 are empty.')
          return

       #print('Number of energy values: %d'%(len(E)))
       print('Number of strain energy terms used for plot: %-d\n'%(len(E)))
       
       plt.rcParams['xtick.labelsize'] = 12
       plt.rcParams['ytick.labelsize'] = 12
       plt.rcParams['font.family'] = 'serif'
       plt.rcParams['axes.labelsize'] = 14
       plt.rcParams['figure.dpi'] = dpi
       plt.rcParams['figure.figsize'] = [4,3] 
 
       if(reverse): colormap=colormap+'_r'
       mycmap=plt.colormaps[colormap] 

       fig, ax = plt.subplots(constrained_layout=True) 
       triangle = plt.Polygon(((0.5,0.5), (0,1), (1, 1)),facecolor='none',edgecolor='gray',lw=2)
       ax.add_patch(triangle)

       im=plt.scatter(NPR1, NPR2,c=E,cmap=mycmap,s=3) 

       plt.xlabel('NPR1')
       plt.ylabel('NPR2')
       plt.ylim(0.5,1.0)
       plt.xlim(0,1)
       cbar= plt.colorbar(im, orientation='vertical',pad = 0.01)
       cbar.set_label('Strain Energy (kcal/mol)', rotation=270,fontsize=12,labelpad=15)
       cbar.ax.tick_params(labelsize=10)
        
       if(savefig):
          plt.savefig(figname,dpi=dpi,bbox_inches='tight',pad_inches = 0.1)       
                                                                          

   ################################################################################

             
   def plot_result(self,energy=None,prop2plot=None,prop2plot_2=None,
                   plt_type='strain',
                   arom_threshold=None,prop2plot_threshold=None,prop_label=None,
                   from_pose=False,
                   nbins=250,incolors=None,
                   colormap='magma',cmap_r=False,
                   dpi=150,savefig=False,figname=None,):        
     
       #E,idx=self.get_ener_vals(frompose=from_pose)
       colors=['#ffbf80','#f7579c','#94b500','#55d6fa','#43e060','#99004d']
       #colors=['#ffbf80','#fc35fc','#99ff33','#80bfff','#99004d','#99004d']
       if(incolors is not None):
          colors=incolors

       if(plt_type=='strain' and prop2plot is None):
          self.plot_estrain_hist(energy=energy,from_pose=from_pose,figname=figname,
                                 nbins=nbins,dpi=dpi,savefig=savefig,c1=colors[3])
                            
       elif(plt_type=='strain' and prop2plot is not None):
          if(prop2plot_threshold is None):
             print("You asked to plot strain energy with a property which is not")
             print("charge,aromatic proportion or NPR")
             print("please provide prop2plot_threshold if you want to group.")
             return
          else:   
             self.plot_estrain_hist(energy=energy,prop2plot=prop2plot,
                                    prop2plot_threshold=prop2plot_threshold,
                                    prop_label=prop_label,
                                    from_pose=from_pose,figname=figname,
                                    nbins=nbins,dpi=dpi,savefig=savefig,
                                    c1=colors[1],c2=colors[2],c3=colors[3],c4=colors[4])
                            
       elif(plt_type=='charge'):
          self.plot_estrain_charge(energy=energy,charges=prop2plot,from_pose=from_pose,figname=figname,
                              nbins=nbins,dpi=dpi,savefig=savefig,
                              c1=colors[1],c2=colors[2],c3=colors[3],c4=colors[4])                        

       elif(plt_type=='aromatic'):

         self. plot_estrain_aromatic(energy=energy,aromP=prop2plot,
                                     threshold=arom_threshold,from_pose=from_pose,
                                     figname=figname,nbins=nbins,dpi=dpi,
                                     savefig=savefig,
                                     c1=colors[1],c2=colors[2],c3=colors[3],c4=colors[4])
               
       elif(plt_type=='npr'):          
          self.plot_estrain_npr(energy=energy,NPR1=prop2plot,NPR2=prop2plot_2,
                                from_pose=from_pose,
                                figname=figname,dpi=dpi,savefig=savefig,
                                colormap=colormap,reverse=cmap_r) 
                                                             
                             

       elif(plt_type=='simple'): 

          self.plot_simple_his(prop2plot,prop_label,
                               val2plot_threshold=prop2plot_threshold,
                               figname=figname,nbins=nbins,dpi=dpi,
                               savefig=savefig,
                               c1=colors[1],c2=colors[2],c3=colors[3],c4=colors[4])
                       
                       
                       
                       