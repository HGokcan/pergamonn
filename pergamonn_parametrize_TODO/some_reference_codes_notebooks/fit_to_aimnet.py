#@title **Optimize dihedral values with respect to AIMNet2**:

#@markdown In this cell, we will fit an empirical energy profile to 
#a reference profile (AIMNet2). We developed a Python version of the 
#[Rotational Profiler code](https://rotprof.lncc.br/index.php) (Rusu *et al.*). 
#This code offers an analytical algorithm for computing classical torsional 
#dihedral parameters, by fitting an empirical energy profile to a reference. 
#The profiles generated here are compatible with functional forms in popular 
#biomolecular force fields like GROMOS, AMBER, OPLS, and CHARMM. To determine 
#the best-fitting sets of parameters, a linear least-squares regression 
#method will be employed.

#@markdown The user can choose the most appropriate fitting to be used, 
#which will be added to the classical model, so that a similar description 
#of relative conformational classical energies will be obtained. 
#It is worth noting that Rotational Profiler does not constrain 
#the phase shifts, δ, to 0°/180°. As comprehensively discussed and 
#previously demonstrated, allowing the use of asymmetrical δ provides a 
#closer fit to the reference curve at expense of portability, as associated 
#potentials may not be transferable between stereoisomers.

import argparse
import logging
import os,sys
import numpy as np
from util import create_dir

                
class fit2aimnet:

   def __init__(self, outdir,coeff_file_name,
                      ref_energies,ref_phis, 
                      mm_energies,mm_phis=None):
   
      self.outdir=outdir
      
      self.coeff_file_name=coeff_file_name
      self.ref_phis=ref_phis
      self.ref_energies=ref_energies
      self.mm_energies=mm_energies
      self.mm_phis=mm_phis
      if(mm_phis is None): self.mm_phis=self.ref_phis
      self.SMALL_REAL = 1.0E-8
      self.pi = 3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679

      
      # Setup logging
            
      if(len(self.mm_phis)!=len(self.ref_phis)):
         print("Number of reference and MM points are not the same")
         sys.exit(-1)

      # FileLogger setup and directory creation
      if not create_dir(self.outdir):
          print("Unable to create directory %s", self.outdir)    
          sys.exit(-1)
          

   def m_prod(self,a, b, ndim):
      c = np.zeros((ndim, ndim))
      a = a.reshape(ndim, ndim)
      b = b.reshape(ndim, ndim)
      for i in range(ndim):
          for j in range(ndim):
              sum = 0.0
              for k in range(ndim):
                  sum += a[k, i] * b[j, k]
              c[j, i] = sum
      return c.ravel()
      
   def mv_prod(self,a, u, ndim):
      v = np.zeros(ndim)
      for i in range(ndim):
          sum = 0.0
          for j in range(ndim):
              sum += a[j * ndim + i] * u[j]
          v[i] = sum
      return v
    
   def m_gjpdiag(self,a, ndim):
      d = 1.0
      l = np.zeros(ndim, dtype=int)
      m = np.zeros(ndim, dtype=int)
  
      for k in range(ndim):
          l[k] = m[k] = k
          biga = a[k * ndim + k]
  
          # Search for largest element
          for j in range(k, ndim):
              for i in range(k, ndim):
                  hold = a[ndim * j + i]
                  if abs(biga) < abs(hold):
                      biga = hold
                      l[k] = i
                      m[k] = j
  
          # Interchange rows
          if l[k] > k:
              for i in range(ndim):
                  hold = -a[k * ndim + i]
                  a[k * ndim + i] = a[l[k] * ndim + i]
                  a[l[k] * ndim + i] = hold
  
          # Interchange columns
          if m[k] > k:
              for i in range(ndim):
                  hold = -a[i * ndim + k]
                  a[i * ndim + k] = a[i * ndim + m[k]]
                  a[i * ndim + m[k]] = hold
  
          # Divide column by minus pivot
          if biga > -self.SMALL_REAL and biga < self.SMALL_REAL:
              return a, 0.0  # Matrix is singular
  
          for i in range(ndim):
              if i != k:
                  a[i * ndim + k] /= -biga
  
          # Reduce matrix
          for i in range(ndim):
              if i != k:
                  for j in range(ndim):
                      if j != k:
                          a[i * ndim + j] += a[i * ndim + k] * a[k * ndim + j]
  
          # Divide row by pivot
          for j in range(ndim):
              if j != k:
                  a[k * ndim + j] /= biga
  
          # Product of pivots
          d *= biga
  
          # Replace pivot by reciprocal
          a[k * ndim + k] = 1.0 / biga
  
      # Final row and column interchange
      for k in range(ndim - 2, -1, -1):
          if l[k] != k:
              for j in range(ndim):
                  hold = a[j * ndim + k]
                  a[j * ndim + k] = -a[j * ndim + l[k]]
                  a[j * ndim + l[k]] = hold
  
          if m[k] != k:
              for i in range(ndim):
                  hold = a[k * ndim + i]
                  a[k * ndim + i] = -a[m[k] * ndim + i]
                  a[m[k] * ndim + i] = hold
  
      return a, d    
    
    
   def fit_dihedral(self,num_active_coeffs,  
                    weights, mult, pshift, 
                    phase_offset, is_active):

                                                                           
      nPTS = len(self.ref_phis)
      N = len(is_active)
      a = np.zeros((N * N))
      atmp = np.zeros((N * N))
      atmp2 = np.zeros((N * N))
      b = np.zeros(N)
      c = np.zeros(N)
      cmod = np.zeros(N)
      fittedcurve = np.zeros(nPTS)
      fittedcoeff = np.zeros(N)
      lwrk = np.zeros(N, dtype=int)
      mwrk = np.zeros(N, dtype=int)
      
      i = 0
      for k in range(N):
          if is_active[k]:
              i += 1
              j = 0
              for l in range(N):
                  if is_active[l]:
                      j += 1
                      sum = 0.0
                      for m in range(nPTS):
                          ph1 = (self.ref_phis[m] - phase_offset[k]) / 360.0 * 2.0 * self.pi
                          ph2 = (self.ref_phis[m] - phase_offset[l]) / 360.0 * 2.0 * self.pi
                          sum += weights[m] * (1.0 + pshift[k] * np.cos(mult[k] * ph1)) * \
                                 (1.0 + pshift[l] * np.cos(mult[l] * ph2))
                      a[num_active_coeffs * (i - 1) + (j - 1)] = sum
      
              sum = 0.0
              for m in range(nPTS):
                  ph = (self.ref_phis[m] - phase_offset[k]) / 360.0 * 2.0 * self.pi
                  sum += weights[m] * (1.0 + pshift[k] * np.cos(mult[k] * ph)) * (self.ref_energies[m] - self.mm_energies[m])
              b[i - 1] = sum
      
      for i in range(num_active_coeffs):
          for j in range(num_active_coeffs):
              atmp[N * i + j] = a[num_active_coeffs * i + j]
      
      a, det = self.m_gjpdiag(a, num_active_coeffs)

      atmp2 = self.m_prod(atmp, a, num_active_coeffs)
      coeffs = self.mv_prod(a, b, num_active_coeffs)
      atmp2 = self.m_prod(atmp, a, num_active_coeffs)
      c = self.mv_prod(a, b, num_active_coeffs)
      cmod = self.mv_prod(a, b, num_active_coeffs)
      
      for m in range(num_active_coeffs):
          fittedcoeff[m] = c[m]
      
      for m in range(nPTS):
          sum1 = 0.0
          sum2 = 0.0
          i = 0
          for k in range(N):
              if is_active[k]:
                  i += 1
                  ph = (self.ref_phis[m] - phase_offset[k]) / 360.0 * 2.0 * self.pi
                  sum1 += c[i - 1] * (1.0 + pshift[k] * np.cos(mult[k] * ph))
                  sum2 += cmod[i - 1] * (1.0 + pshift[k] * np.cos(mult[k] * ph))
          fittedcurve[m] = self.mm_energies[m] + sum1
      
      return fittedcurve, fittedcoeff    
    
   def calculate_rmse(self,predicted, actual):
      return np.sqrt(np.mean((predicted - actual) ** 2))    

   def run(self):    
       
      # Define your parameters here
      mult = [0, 1, 1, 2, 2, 3, 6]
      pshift = [1, 1, 1, 1, 1, 1, 1]
      phase_offsets = [0, 0, 120, 0, 120, 0, 0]
      is_active = [1, 1, 1, 1, 1, 1, 1]  # Activate coefficients

      run_sequences = [[3],
                       [0, 3],
                       [0, 3, 5],
                       [0, 3, 5, 6],
                       [0, 1, 3, 5, 6],
                       [0, 1, 2, 3, 5, 6],
                       [0, 1, 2, 3, 4, 5, 6]]

      # Calculate the number of active coefficients
      num_active_coeffs = sum(is_active)

      # Adjust reference and MM energy profiles
      self.minimum_ref_value = min(self.ref_energies)
      self.minimum_mm_value = min(self.mm_energies)

      if abs(self.minimum_ref_value) > self.SMALL_REAL:
          self.ref_energies = [ene - self.minimum_ref_value for ene in self.ref_energies]

      if abs(self.minimum_mm_value) > self.SMALL_REAL:
          self.mm_energies = [ene - self.minimum_mm_value for ene in self.mm_energies]

      # Fitting process
      weights = [1.0] * len(self.ref_phis)  # Assuming equal weights for simplicity

      fitted_curves = []
      multiplicity_list = []
      phase_offset_list = []
      fitted_coefficients_list = []

      rmse_file_name = f"{self.coeff_file_name}_rmse.dat"
      with open(rmse_file_name, 'w') as f_rmse:
           f_rmse.write("run_index\tRMSE\n")
             
      prev_rmse=1000.0               
      for run_index, sequence in enumerate(run_sequences, start=1):
          # Select elements based on the current sequence
          selected_mult = [mult[i] for i in sequence]
          selected_pshift = [pshift[i] for i in sequence]
          selected_phase_offset = [phase_offsets[i] for i in sequence]
          selected_is_active = [1] * len(sequence)  # Activate all selected elements

          NCOEF = sum(selected_is_active)
          NUM_BAS_FCT = sum(selected_is_active)
          N = sum(selected_is_active)

          #print(len(sequence))
          # Run the fitting function
          fitted_curve, fitted_coeff = self.fit_dihedral(len(sequence),
                                                         weights,
                                                         selected_mult,
                                                         selected_pshift,
                                                         selected_phase_offset,
                                                         selected_is_active)
                                                         
                                                         
          fitted_curves.append(fitted_curve)

          # Write header line
          #print("Multiplicity\tOffset\tCoefficient")

          # Write data
          #for mult1, offset, coeff in zip(selected_mult, selected_phase_offset, fitted_coeff):
          #    print(f"{mult1}\t{offset}\t{coeff}")

          rmse = self.calculate_rmse(fitted_curve, self.ref_energies)

          
          #print(f"RMSE for fitted curve {run_index}: {rmse}\n")
         
          #for mult1, offset, coeff in zip(selected_mult, selected_phase_offset, fitted_coeff):
          #    multiplicity_list.append(mult1)
          #    phase_offset_list.append(offset)
          #    fitted_coefficients_list.append(coeff)

          # Save fitted_curve and fitted_coeff to files
          curve_file_name = f"{self.coeff_file_name}_fitted_curve_{run_index}.dat"
          coeff_file_name = f"{self.coeff_file_name}_fitted_coefficients_{run_index}.dat"

          #save rmse
          with open(rmse_file_name, 'a') as f_rmse:   
               f_rmse.write(f"{run_index}\t{rmse}\n")  

          # Save fitted curve
          with open(curve_file_name, 'w') as f_curve:
              for phi, energy in zip(self.ref_phis, fitted_curve):  # Assuming first fitted curve
                  f_curve.write(f"{phi} {energy}\n")

          # Save fitted coefficients
          with open(coeff_file_name, 'w') as f_coeff:
              # Write header line
              f_coeff.write("Multiplicity\tOffset\tCoefficient\n")

              # Write data
              for mult1, offset, coeff in zip(selected_mult, selected_phase_offset, fitted_coeff):
                  multiplicity_list.append(mult1)
                  phase_offset_list.append(offset)
                  fitted_coefficients_list.append(coeff)
                  f_coeff.write(f"{mult1}\t{offset}\t{coeff}\n")

          if rmse<prev_rmse: 
             min_err_id=run_index
          
          prev_rmse=rmse   
          
      
      
       
      return multiplicity_list,phase_offset_list,fitted_coefficients_list,min_err_id
    
    
          
      
      
      
      
      
      
      
      

        
