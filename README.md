![alt text](./pergamonn_logo/pergamonn_logo_tiffany_blue_on_black.png)

All tests are performed with aimnet. Please read README file for details. 

## CONDA ENV 


conda create -n "pergamonn" python=3.12

conda activate pergamonn


#mamba install pytorch::pytorch torchvision torchaudio -c pytorch #if you have GPU install accordingly

mamba install conda-forge::torchani #this installs pytorch too but for CPU

#single line

mamba install anaconda::pandas anaconda::scikit-learn numba::numba conda-forge::psutil anaconda::yaml anaconda::pyyaml conda-forge::ase conda-forge::openbabel conda-forge::rdkit 

#mamba install anaconda::pandas

#mamba install anaconda::scikit-learn

#mamba install numba::numba

#mamba install conda-forge::psutil

#mamba install anaconda::yaml

#mamba install anaconda::pyyaml

#mamba install conda-forge::ase 

#mamba install conda-forge::openbabel 

#mamba install conda-forge::rdkit


#after installing openeye 

#if you do not have license, you will get error while running where it is needed

#cp oe_license.txt to where you want (e.g. in my case /Users/gokcan/opt/anaconda3/envs/oepython/)

#and in your ~/.bashrc (or ~/.bash_profile) put 

#export OE_LICENSE=YOUR_PATH (e.g. OE_LICENSE=/Users/gokcan/opt/anaconda3/envs/oepython/oe_license.txt)

mamba install openeye::openeye-toolkits 


mamba install -c conda-forge openmm

mamba install conda-forge::parmed

mamba install conda-forge::openff-toolkit

mamba install conda-forge::openmmforcefields

#mamba install -c conda-forge jupyterlab
