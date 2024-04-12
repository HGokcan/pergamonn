import os
import sys
import torch
from aimnet_models.aimnet_gas_ase import AIMNet2Calculator as AIMNet2Calculator_gas

class get_calculator:

  def __init__(self,model_name='wb97m',
                    isensemble=True,
                    model_no=0,
                    is_qbc=False):
     
     self.model_name=model_name
     self.isensemble=isensemble
     self.model_no=model_no
     self.is_qbc=is_qbc

     
     
  def gas_models(self):
         
    tstr='' 
    hstr="aimnet2_"
    if(self.model_name=="wb97m"): tstr="-d3" 

    if(self.isensemble):
        aimnet_model_name=hstr+self.model_name+tstr+"_ens.jpt"
        model_gas=os.path.join(os.path.dirname(__file__),aimnet_model_name)
    else:  
        aimnet_model_name=hstr+self.model_name+tstr+"_"+str(self.model_no)+".jpt" 
        model_gas=os.path.join(os.path.dirname(__file__),aimnet_model_name)
               
    aimnet_gas = torch.jit.load(model_gas)   
    for p in aimnet_gas.parameters():
        p.requires_grad_(False)
                    
    calculator_gas=AIMNet2Calculator_gas(aimnet_gas)
              

    return calculator_gas
        
  def qbc_models(self):   

   calculators=None
   model_nums=[0,1,2,3]
   calculators=[None,None,None,None]
   tstr='' 
   hstr="aimnet2_"
   if(self.model_name=="wb97m"): tstr="-d3"
      
   for m in model_nums:
          aimnet_model_name=hstr+self.model_name+tstr+"_"+str(m)+".jpt" 
          model_gas=os.path.join(os.path.dirname(__file__),aimnet_model_name)
          aimnet_gas = torch.jit.load(model_gas)
          for p in aimnet_gas.parameters():
              p.requires_grad_(False)
          calculator_gas=AIMNet2Calculator_gas(aimnet_gas)   
          calculators[m]=calculator_gas


   return calculators
                    
  def run(self):     

   calculator_gas=None
   qbc_calculators=None 

   if(self.is_qbc): 
      calculators=self.qbc_models()  
   else:
      calculators=self.gas_models()

   
   return calculators
   
   
   
    
            
              