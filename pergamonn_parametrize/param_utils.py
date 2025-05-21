import os
import matplotlib.pyplot as plt
import numpy as np

from matplotlib import rc
from scipy import interpolate

rc('font',**{'family':'serif','serif':['Times']})
rc('text', usetex=True)

def plot_all(dih2plot,eaim2plot,emm2plot,fit_curve_dict,tid,figout,smallff):                          
                          
    #dark blue, red, yellow, green
    colors=['#26547C','#EF476F','#ffbe0b','#06D6A0']
    #blue, red, yellow, green
    colors=['#118AB2','#EF476F','#ffbe0b','#06D6A0']

    colors=['#302f2f','#0294e3',
            "#00CCCC","#FC74FD","#FF9980","#fcc200","#63B76C","#C9A0DC","#fc6f65"] 
                        
    fig = plt.figure(figsize=(6,4))
    ax = plt.subplot(111)

    
    #bspline = interpolate.make_interp_spline(dih2plot, eaim2plot)
    #x_new = np.linspace(-180, 180, 60)
    #y_new = bspline(x_new)

    ax.plot(dih2plot, eaim2plot, linewidth = 2, color=colors[0],label = 'aimnet')
    ax.plot(dih2plot, emm2plot, linewidth = 2, color=colors[1],label = smallff+'(bcc)')
    colid=2
    for k,v in fit_curve_dict.items():
        degrees=v[0]
        curve=v[1]
        rmse=v[2]
        clabel=f"nfunction={k}  (rmse=%3.2f)"%(rmse)
        ax.plot(degrees, curve, linewidth = 1, linestyle='dashed',color=colors[colid],label = clabel)
        colid=colid+1
    #ax.plot(dih2plot, enervals, linewidth = 1.5, color=colors[2],label = 'fited values')
    #ax.plot(dih2plot, Erel_mm_fit, linewidth = 1.5, linestyle='dashed', color=colors[3],label = 'fitted gaff-2.11')
   
    
    plt.xticks(np.arange(min(dih2plot), max(dih2plot)+1, 60.0))
    plt.xlim([-180, 180])
    plt.legend(frameon=True)
    plt.xlabel('Dihedral Angle Degree',fontsize=16)
    plt.ylabel('Relative energy (kcal/mol)',fontsize=16)
    newtid='Torsion : '+tid
    plt.title(newtid,fontsize=18)


    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.rc('legend',fontsize=14)
    

    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2),
              fancybox=True, shadow=True, ncol=2)

    pltout=figout+"_fitting.png"
    plt.savefig(pltout, dpi=600, bbox_inches='tight')



    plt.close()


def plot_all0(dih2plot,eaim2plot,emm2plot,enervals,Erel_mm_fit,tid,figout):

    #dark blue, red, yellow, green
    colors=['#26547C','#EF476F','#ffbe0b','#06D6A0']
    #blue, red, yellow, green
    colors=['#118AB2','#EF476F','#ffbe0b','#06D6A0']
    
    fig = plt.figure(figsize=(6,4))
    ax = plt.subplot(111)

    ax.plot(dih2plot, eaim2plot, linewidth = 2, color=colors[0],label = 'aimnet')
    ax.plot(dih2plot, emm2plot, linewidth = 2, color=colors[1],label = 'gaff-2.11')
    ax.plot(dih2plot, enervals, linewidth = 1.5, color=colors[2],label = 'fited values')
    ax.plot(dih2plot, Erel_mm_fit, linewidth = 1.5, linestyle='dashed', color=colors[3],label = 'fitted gaff-2.11')
   
    
    plt.xticks(np.arange(min(dih2plot), max(dih2plot)+1, 60.0))
    plt.xlim([-180, 180])
    plt.legend(frameon=True)
    plt.xlabel('Dihedral Angle Degree',fontsize=16)
    plt.ylabel('Relative energy (kcal/mol)',fontsize=16)
    newtid='Torsion : '+tid
    plt.title(newtid,fontsize=18)


    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.rc('legend',fontsize=14)
    

    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2),
              fancybox=True, shadow=True, ncol=2)

    pltout=figout+"_fitting.png"
    plt.savefig(pltout, dpi=600, bbox_inches='tight')



    plt.close()


# Function to create directories
def create_dir(path):
    """Create a directory if it does not exist."""
    try:
        os.makedirs(path, exist_ok=True)
        return True
    except OSError as e:
        if e.errno != errno.EEXIST:
            print(f"Error creating directory {path}: {e}", file=sys.stdout , flush=True)
            return False
        return True  # Directory already exists
        
        
        
        