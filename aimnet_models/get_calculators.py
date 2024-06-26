import os
import sys
import torch

import torchani

from aimnet_models.aimnet_calculator_nb import AIMNet2Calculator,AIMNet2Calculator_NB
from aimnet_models.aimnet_gas_ase import AIMNet2Calculator as AIMNet2Calculator_gas

from aimnet_models.aimnet_calculator import AIMNet2Calculator as AIMNet2Calculator_solv

class get_calculator:

  def __init__(self,model,sol_model_name=None,
                    gas_model_name=None,
                    esol=True,
                    egas=True,
                    isensemble=False,
                    model_no=0,
                    is_qbc=False,
                    is_NB=False,
                    only_names=False):
     
     self.model=model
     self.sol_model_name=sol_model_name
     self.gas_model_name=gas_model_name.strip("_gas")
     self.egas=egas
     self.esol=esol
     self.isensemble=isensemble
     self.model_no=model_no
     self.is_qbc=is_qbc
     self.is_NB=is_NB
     self.only_names=only_names

     
     
  def gas_models(self,model_file_names):
          
         tstr='' 
         hstr="aimnet2_"
         if(self.gas_model_name=="wb97m"): tstr="-d3" 

         if(self.isensemble):
            aimnet_gas_model_name=hstr+self.gas_model_name+tstr+"_ens.jpt"
            model_gas=os.path.join(os.path.dirname(__file__),aimnet_gas_model_name)
         else:  
            aimnet_gas_model_name=hstr+self.gas_model_name+tstr+"_"+str(self.model_no)+".jpt" 
            model_gas=os.path.join(os.path.dirname(__file__),aimnet_gas_model_name)
         
         model_file_names.append(aimnet_gas_model_name.split('/')[-1])  
             
         if(not self.only_names):
            aimnet_gas = torch.jit.load(model_gas)   
            for p in aimnet_gas.parameters():
               p.requires_grad_(False)
                    
            calculator_gas=AIMNet2Calculator_gas(aimnet_gas)

         else:
            calculator_gas=None

         return calculator_gas,model_file_names

         
                          
  def qbc_models(self,model_file_names):   

      calculators=None

      model_nums=[0,1,2,3]
      calculators=[None,None,None,None]
      tstr='' 
      hstr="aimnet2_"
      if(self.gas_model_name=="wb97m"): tstr="-d3"
      
      for m in model_nums:
          aimnet_gas_model_name=hstr+self.gas_model_name+tstr+"_"+str(m)+".jpt" 
          model_gas=os.path.join(os.path.dirname(__file__),aimnet_gas_model_name)
          model_file_names.append(aimnet_gas_model_name.split('/')[-1])
          
          if(not self.only_names):
             aimnet_gas = torch.jit.load(model_gas)
             for p in aimnet_gas.parameters():
                 p.requires_grad_(False)
             calculator_gas=AIMNet2Calculator_gas(aimnet_gas)   
             calculators[m]=calculator_gas
             
          else: calculators[m]=None

      return calculators,model_file_names
                    
  def run(self):     

   model_file_names=[]
   calculator_gas=None
   calculator_sol=None
   qbc_calculators=None
   
   if(self.model=='ani'):
      #print('MODEL: ani')
      self.sol_model_name='ani2x_gas'      
      self.gas_model_name='ani2x_gas'

      if(not self.only_names):
         #if(self.esol):
         #   calculator_sol=torchani.models.ANI2x().ase()
         #   calculators=[calculator_sol]
         #if(self.egas):   
         calculator_gas=torchani.models.ANI2x().ase()   
         calculator_sol=None
            
            
      else: 
         calculator_sol=None
         calculator_gas=None

         
      model_file_names=[self.gas_model_name]
      
      
   if(self.model=='aimnet'):
      if(self.esol):   
         if(self.is_NB):

            if(self.isensemble):
               aimnet_opt_model_name=self.sol_model_name+"_ens_nb_f.jpt"
               model=os.path.join(os.path.dirname(__file__),aimnet_opt_model_name)
               model_file_names.append(aimnet_opt_model_name.split('/')[-1])
               #print('model names in get_calculator:',model_file_names,file=sys.stdout , flush=True)
            else:   
               #aimnet_opt_model_name=self.sol_model_name+"_"+str(self.model_no)+"_nb.jpt"
               if(self.sol_model_name=='b973c_cpcm'):
                  aimnet_opt_model_name=self.sol_model_name+"_0_nb.jpt"
                  model=os.path.join(os.path.dirname(__file__),aimnet_opt_model_name)
                  model_file_names.append(aimnet_opt_model_name.split('/')[-1])
            
            if(not self.only_names):
               aimnet = torch.jit.load(model)   
               for p in aimnet.parameters():
                 p.requires_grad_(False)
               calculator_sol=AIMNet2Calculator_NB(aimnet)

            else: 
               calculator_sol=None
            
         else:

            if(self.sol_model_name=='b973c_cpcm'):
               model=os.path.join(os.path.dirname(__file__),'b973c_cpcm_ens_f.jpt')
               model_file_names.append(model.split('/')[-1])

            elif(self.sol_model_name=='wb97m_cpcm'):
               model=os.path.join(os.path.dirname(__file__),'wb97m_cpcm_ens_f.jpt')
               model_file_names.append(model.split('/')[-1])
               
                           
            if(not self.only_names):
               aimnet = torch.jit.load(model)   
               for p in aimnet.parameters():
                   p.requires_grad_(False)
               calculator_sol=AIMNet2Calculator_solv(aimnet)

            else: 
               calculator_sol=None      
                 
      if(self.egas):            
         calculator_gas,model_file_names=self.gas_models(model_file_names)

      if(self.is_qbc): 
         qbc_calculators,model_file_names=self.qbc_models(model_file_names)
         #print(model_file_names)
         
   if(self.esol): calculators=[calculator_sol]  
   else:calculators=[] 
   
   if(self.egas and not self.only_names): calculators.append(calculator_gas) 
   if(qbc_calculators is not None and not self.only_names):  calculators.extend(qbc_calculators)  

   #print("calculators",calculators)
   
   return calculators,model_file_names
   
   
   
    
            
              