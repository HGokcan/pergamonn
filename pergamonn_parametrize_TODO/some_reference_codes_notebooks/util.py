import os
import matplotlib.pyplot as plt
import numpy as np

def plot_all(dih2plot,eaim2plot,emm2plot,enervals,Erel_mm_fit,tid,figout):


    fig = plt.figure(figsize=(6,4))
    ax = plt.subplot(111)

    ax.plot(dih2plot, eaim2plot, linewidth = 1.5, marker='o',markersize=5,label = 'aimnet')
    ax.plot(dih2plot, emm2plot, linewidth = 1.5, marker='o',markersize=5,label = 'gaff')
    ax.plot(dih2plot, enervals, linewidth = 1.5, marker='o',markersize=5,label = 'fit')
    ax.plot(dih2plot, Erel_mm_fit, linewidth = 1.5, marker='s',markersize=2.5,label = 'fit-mm-min')
    
    plt.xticks(np.arange(min(dih2plot), max(dih2plot)+1, 60.0))
    plt.xlim([-180, 180])
    plt.legend(frameon=True)
    plt.xlabel('Dihedral Angle Degree')
    plt.ylabel('Relative energy (kcal/mol)')
    plt.title(tid)


    # Shrink current axis by 20%
    box = ax.get_position()
    ax.set_position([box.x0, box.y0, box.width * 0.8, box.height])

    # Put a legend to the right of the current axis
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))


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
            print(f"Error creating directory {path}: {e}")
            return False
        return True  # Directory already exists