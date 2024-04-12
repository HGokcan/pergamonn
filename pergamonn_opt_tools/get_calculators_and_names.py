from aimnet_models.get_calculators import get_calculator

def get_calculators(model,
                    egas,esol,
                    gas_model_name,sol_model_name,
                    isensemble,model_no,do_qbc,is_NB=False,
                    single_model=False):
  
  
      out_calculator_solv=None
      out_calculator_gas=None
      out_qbc_calculators=None
      out_model_names=None
      out_qbc_model_names=None
      out_model_file_name=None
      out_qbc_model_file_names=None
      
      
      if(egas): 
         out_model_names=[gas_model_name]
      else: 
         out_model_names=[sol_model_name]
           
      get_models=get_calculator(model,
                                sol_model_name=sol_model_name,
                                gas_model_name=gas_model_name,
                                esol=esol,
                                egas=egas,
                                isensemble=isensemble,
                                model_no=model_no,
                                is_qbc=do_qbc,
                                is_NB=is_NB)  
                                   

      calculators,model_file_names=get_models.run()

      if(esol):
         out_calculator_solv=calculators[0]
         out_model_file_name=model_file_names[0]
                
      else:  
         out_calculator_gas=calculators[0]
         out_model_file_name=model_file_names[0]
         
         if(single_model):
            headstr=out_model_names[0]
            m=model_file_names[0]
            new_model_name=headstr+'_'+m.split('.')[0].split('_')[-1]
            out_model_names[0]=new_model_name
            
         if(do_qbc):
   
            out_qbc_model_file_names=model_file_names[1:] 
            out_qbc_calculators=calculators[1:]
             
            qbc_models=model_file_names[-4:]
            headstr=out_model_names[0]
            new_mnames=[headstr+'_'+m.split('.')[0].split('_')[-1] for m in qbc_models]
            out_qbc_model_names=new_mnames


      out_calculators=[out_calculator_solv,out_calculator_gas,out_qbc_calculators]
      out_names=[out_model_names,out_qbc_model_names]
      out_file_names=[out_model_file_name,out_qbc_model_file_names]
      
      return out_calculators, out_names, out_file_names




