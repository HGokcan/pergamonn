import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import matplotlib.colors as colors
import seaborn as sns 


def plot_1d(dihedral,energies,model_name,torsion,png_out,plt_type='dihedral'):
    
    fig, ax = plt.subplots(figsize=(5,3))

    plt.plot(dihedral, energies, 
            linewidth = 1.5, 
            color='#00b8e6',
            label = model_name)

    if(plt_type=='bond'):   
       xstep=float(abs(dihedral[0]-dihedral[1]))  
       plt.xticks(np.arange(min(dihedral), max(dihedral)+0.001, xstep),rotation=90,fontsize=8)
       plt.xlim(min(dihedral),max(dihedral)+0.001)
                      
    else: 
       xstep=int(abs(dihedral[0]-dihedral[1]))      
       plt.xticks(np.arange(min(dihedral), max(dihedral)+1, xstep),rotation=90,fontsize=8)
       plt.xlim(min(dihedral),max(dihedral)+1)
    
    xl=r'Dihedral Angle Degree'+'\n(atom indices: '+torsion+')'
    plt.xlabel(xl,fontsize=8)
    plt.ylabel('Relative energy (kcal/mol)',fontsize=8)
    plt.yticks(fontsize=8)
    
    plt.grid(axis='x', linestyle=':',color='#d9d9d9')
    
    # Shrink current axis's height by 10% on the bottom
    box = ax.get_position()
    ax.set_position([box.x0, box.y0 + box.height * 0.1,
                     box.width, box.height * 0.9])
                 
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.35),
              fancybox=True, shadow=False, ncol=2,fontsize=8)
          
          
    plt.savefig(png_out+'.png', dpi=600, bbox_inches='tight')

def plot_2d(xvalues,yvalues,energies,model_name,fixed_indices,png_out,plt_type='dihedral'):

    if(plt_type=='dihedral'):
       xl=r'Dihedral Angle Degree'+'\n(atom indices: '+fixed_indices[0]+')'
       yl=r'Dihedral Angle Degree'+'\n(atom indices: '+fixed_indices[1]+')'

    elif(plt_type=='angle'):
       xl=r'Angle Degree'+'\n(atom indices: '+fixed_indices[0]+')'
       yl=r'Angle Degree'+'\n(atom indices: '+fixed_indices[1]+')'
    elif(plt_type=='bond'):
       xl=r'Bond Distance'+'\n(atom indices: '+fixed_indices[0]+')'
       yl=r'Bond Distance'+'\n(atom indices: '+fixed_indices[1]+')'       
           
    x=[i for i in xvalues]
    y=[i for i in yvalues]
    z=energies
    zmin=min([min(e) for e in z])
    zmax=max([max(e) for e in z])

    xstep=int(abs(x[0]-x[1]))
    #plt.figure(figsize=(12, 8))
    fig, ax = plt.subplots(figsize=(5,4))

    im = plt.imshow(z,plt.get_cmap('jet',15),
                    interpolation='gaussian', alpha=1, 
                    extent = [min(x), max(x), min(y), max(y)],
                    aspect='auto',
                    origin='lower')
                                        
    plt.xlabel(xl, fontsize = 14) #, fontweight = 'bold')
    plt.ylabel(yl, fontsize = 14) #, fontweight = 'bold')

    cbar1 = plt.colorbar(orientation="vertical", shrink=0.85, pad=0.05)
    cbar1.ax.tick_params(labelsize=8)
    cbar1.set_label('Relative Energy (kcal/mol)',fontsize = 8)
    
    if(plt_type=='bond'):
      plt.yticks(np.arange(min(y),max(y)+0.01,0.2),size=8)
      plt.xticks(np.arange(min(x),max(x)+0.01,0.2),rotation=90,size=8)
          
    else:
      plt.yticks(range(min(y),max(y)+1,30),size=8)
      plt.xticks(range(min(x),max(x)+1,30),rotation=90,size=8)

    plt.title(model_name)
                      
    plt.savefig(png_out+'.png', dpi=600, bbox_inches='tight')



inp=sys.argv[1]
pes_type=str(sys.argv[2])
label_in=sys.argv[3]
model_name=sys.argv[4]
plt_label=model_name+'-'+label_in

h2kcal=627.51

if(pes_type=='dihedral'):
   dkey='constrained_dih'
elif(pes_type=='angle'):
   dkey='constrained_ang'   
elif(pes_type=='bond'):
   dkey='constrained_bond'


with open(inp) as injson:      
   indict=json.load(injson)
 
molecules=[key for key in indict.keys()] 
for molecule in molecules:  
    results=indict[molecule]

    torsions=results[dkey]
    if(len(torsions)==1): dimension=1
    elif(len(torsions)==2): dimension=2

    dihedral_1=None
    dihedral_2=None
    _d=[key.strip('E_hartrees_') for key in results.keys() if 'E_hartrees' in key]
    #print(_d)
    if dimension==1:
       if(pes_type=='bond'):dihedral_1=[float(d) for d in _d]
       else: dihedral_1=[int(float(d)) for d in _d]
       
       _ener=[float(results[key]) for key in results.keys() if 'E_hartrees' in key]
       energies=[(e-min(_ener))*h2kcal for e in _ener]
       energies=np.array(energies)
       
       _t=[str(i) for i in torsions[0]] #.strip('[').strip(']')
       t=','.join(_t)
       plot_1d(dihedral_1,energies,plt_label,t,inp.split('/')[-1].split('.')[0],plt_type=pes_type)
       
    elif dimension==2:
       if(pes_type=='bond'):
          dihedral_1=[float(d.split('_')[0]) for d in _d]
          dihedral_2=[float(d.split('_')[1]) for d in _d]
                 
       else:
          dihedral_1=[int(float(d.split('_')[0])) for d in _d]
          dihedral_2=[int(float(d.split('_')[1])) for d in _d]

       dval1=set(dihedral_1)
       dval2=set(dihedral_2)

       _energies=[]
       all_e=[float(val) for key,val in results.items() if 'E_hartrees' in key]
       e_min=min(all_e)
       e_max=max(all_e)
       rel_e=[ (e-e_min)*h2kcal for e in all_e]

       energies=np.zeros(shape=(len(dval1),len(dval2)))
       dval1=np.sort(np.array(list(dval1)))
       dval2=np.sort(np.array(list(dval2)))

       for i,d1 in enumerate(dval1):
           if(pes_type=='bond'):
              e_row=[float(results['E_hartrees_'+str(d1)+'0_'+str(d2)+'0']) for d2 in dval2]
           else:
              e_row=[float(results['E_hartrees_'+str(d1)+'_'+str(d2)]) for d2 in dval2]
              
           rel_e_row=[(e-e_min)*h2kcal for e in e_row]
           energies[i]=rel_e_row

       
       _t=[str(i) for i in torsions[0]] 
       t1=','.join(_t)
       _t=[str(i) for i in torsions[1]] 
       t2=','.join(_t)
       in_t=[t1,t2]
        
   
       dih1=[d for d in list(dval1)]
       dih2=[d for d in list(dval2)]
       
       plot_name=inp.split('/')[-1].split('.')[0].strip('_ani')+"_"+model_name+'_'+label_in
       plot_2d(dih1,dih2,energies,plt_label,in_t,plot_name,plt_type=pes_type) 

       #plot_2D_2(dih1,dih2,energies,figname=inp.split('/')[-1].split('.')[0],type='torsion')      


   