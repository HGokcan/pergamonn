import os
import numpy as np
import math

# FileLogger class
class get_dict_params:
    def __init__(self,fitted_coefficients,
                      phase_offset,
                      multiplicity,
                      dihedrals,
                      mm_energy,
                      nfunctions=3):

       self.functions=str(nfunctions)
       self.fitted_coefficients=fitted_coefficients
       self.phase_offset=phase_offset
       self.multiplicity=multiplicity
       self.angles=dihedrals
       self.mm=mm_energy
    
    def get_PK_IDIVF_list(self):   
    
        PK_IDIVF1 = self.fitted_coefficients[0]
        PK_IDIVF2 = self.fitted_coefficients[1:3]
        PK_IDIVF3 = self.fitted_coefficients[3:6]
        PK_IDIVF4 = self.fitted_coefficients[6:10]
        PK_IDIVF5 = self.fitted_coefficients[10:15]
        PK_IDIVF6 = self.fitted_coefficients[15:21]
        PK_IDIVF7 = self.fitted_coefficients[21:28]
        
        return PK_IDIVF1,PK_IDIVF2,PK_IDIVF3,PK_IDIVF4,PK_IDIVF5,PK_IDIVF6,PK_IDIVF7

    def get_PHASE_list(self):   
    
        PHASE1 = self.phase_offset[0]
        PHASE2 = self.phase_offset[1:3]
        PHASE3 = self.phase_offset[3:6]
        PHASE4 = self.phase_offset[6:10]
        PHASE5 = self.phase_offset[10:15]
        PHASE6 = self.phase_offset[15:21]
        PHASE7 = self.phase_offset[21:28]
        
        return PHASE1,PHASE2,PHASE3,PHASE4,PHASE5,PHASE6,PHASE7

    def get_PN_list(self): 
    
        PN1 = self.multiplicity[0]
        PN2 = self.multiplicity[1:3]
        PN3 = self.multiplicity[3:6]
        PN4 = self.multiplicity[6:10]
        PN5 = self.multiplicity[10:15]
        PN6 = self.multiplicity[15:21]
        PN7 = self.multiplicity[21:28]
        
        return PN1,PN2,PN3,PN4,PN5,PN6,PN7

    
    def run(self): 
    
        PK_IDIVF1,PK_IDIVF2,PK_IDIVF3,PK_IDIVF4,PK_IDIVF5,PK_IDIVF6,PK_IDIVF7=self.get_PK_IDIVF_list()
        PHASE1,PHASE2,PHASE3,PHASE4,PHASE5,PHASE6,PHASE7=self.get_PHASE_list()
        PN1,PN2,PN3,PN4,PN5,PN6,PN7=self.get_PN_list()

    
        enervals=[]
        
        if self.functions == "1":
            dict_params = {0: [PK_IDIVF1, PHASE1, PN1]}
            for i, ANGLE in enumerate(self.angles):
                EDIHEDRAL1 = PK_IDIVF1 * (1 + math.cos(math.radians(PN1 * ANGLE - PHASE1)))
                enervals.append(EDIHEDRAL1 + self.mm[i])

        elif self.functions == "2":
            dict_params = {1: [PK_IDIVF2[1], PHASE2[1], PN2[1]]}
            for i, ANGLE in enumerate(self.angles):
                EDIHEDRAL2 = PK_IDIVF2[1] * (1 + math.cos(math.radians(PN2[1] * ANGLE - PHASE2[1])))
                enervals.append(EDIHEDRAL2 + self.mm[i])

        elif self.functions == "3":
            dict_params = {1: [PK_IDIVF3[1], PHASE3[1], PN3[1]], 2: [PK_IDIVF3[2], PHASE3[2], PN3[2]]}
            for i, ANGLE in enumerate(self.angles):
                EDIHEDRAL2 = PK_IDIVF3[1] * (1 + math.cos(math.radians(PN3[1] * ANGLE - PHASE3[1])))
                EDIHEDRAL3 = PK_IDIVF3[2] * (1 + math.cos(math.radians(PN3[2] * ANGLE - PHASE3[2])))
                enervals.append(EDIHEDRAL2 + EDIHEDRAL3 + self.mm[i])

        elif self.functions == "4":
            dict_params = {1: [PK_IDIVF4[1], PHASE4[1], PN4[1]], 2: [PK_IDIVF4[2], PHASE4[2], PN4[2]], 3: [PK_IDIVF4[3], PHASE4[3], PN4[3]]}
            for i, ANGLE in enumerate(self.angles):
                EDIHEDRAL2 = PK_IDIVF4[1] * (1 + math.cos(math.radians(PN4[1] * ANGLE - PHASE4[1])))
                EDIHEDRAL3 = PK_IDIVF4[2] * (1 + math.cos(math.radians(PN4[2] * ANGLE - PHASE4[2])))
                EDIHEDRAL4 = PK_IDIVF4[3] * (1 + math.cos(math.radians(PN4[3] * ANGLE - PHASE4[3])))
                enervals.append(EDIHEDRAL2 + EDIHEDRAL3 + EDIHEDRAL4 + self.mm[i])

        elif self.functions == "5":
            dict_params = {1: [PK_IDIVF5[1], PHASE5[1], PN5[1]], 2: [PK_IDIVF5[2], PHASE5[2], PN5[2]], 3: [PK_IDIVF5[3], PHASE5[3], PN5[3]], 4: [PK_IDIVF5[4], PHASE5[4], PN5[4]]}
            for i, ANGLE in enumerate(self.angles):
                EDIHEDRAL2 = PK_IDIVF5[1] * (1 + math.cos(math.radians(PN5[1] * ANGLE - PHASE5[1])))
                EDIHEDRAL3 = PK_IDIVF5[2] * (1 + math.cos(math.radians(PN5[2] * ANGLE - PHASE5[2])))
                EDIHEDRAL4 = PK_IDIVF5[3] * (1 + math.cos(math.radians(PN5[3] * ANGLE - PHASE5[3])))
                EDIHEDRAL5 = PK_IDIVF5[4] * (1 + math.cos(math.radians(PN5[4] * ANGLE - PHASE5[4])))
                enervals.append(EDIHEDRAL2 + EDIHEDRAL3 + EDIHEDRAL4 + EDIHEDRAL5 + self.mm[i])

        elif self.functions == "6":
            dict_params = {1: [PK_IDIVF6[1], PHASE6[1], PN6[1]], 2: [PK_IDIVF6[2], PHASE6[2], PN6[2]], 3: [PK_IDIVF6[3], PHASE6[3], PN6[3]], 4: [PK_IDIVF6[4], PHASE6[4], PN6[4]], 5: [PK_IDIVF6[5], PHASE6[5], PN6[5]]}
            for i, ANGLE in enumerate(self.angles):
                EDIHEDRAL2 = PK_IDIVF6[1] * (1 + math.cos(math.radians(PN6[1] * ANGLE - PHASE6[1])))
                EDIHEDRAL3 = PK_IDIVF6[2] * (1 + math.cos(math.radians(PN6[2] * ANGLE - PHASE6[2])))
                EDIHEDRAL4 = PK_IDIVF6[3] * (1 + math.cos(math.radians(PN6[3] * ANGLE - PHASE6[3])))
                EDIHEDRAL5 = PK_IDIVF6[4] * (1 + math.cos(math.radians(PN6[4] * ANGLE - PHASE6[4])))
                EDIHEDRAL6 = PK_IDIVF6[5] * (1 + math.cos(math.radians(PN6[5] * ANGLE - PHASE6[5])))
                enervals.append(EDIHEDRAL2 + EDIHEDRAL3 + EDIHEDRAL4 + EDIHEDRAL5 + EDIHEDRAL6 + self.mm[i])

        elif self.functions == "7":
            dict_params = {1: [PK_IDIVF7[1], PHASE7[1], PN7[1]], 2: [PK_IDIVF7[2], PHASE7[2], PN7[2]], 3: [PK_IDIVF7[3], PHASE7[3], PN7[3]], 4: [PK_IDIVF7[4], PHASE7[4], PN7[4]], 5: [PK_IDIVF7[5], PHASE7[5], PN7[5]], 6: [PK_IDIVF7[6], PHASE7[6], PN7[6]]}
            for i, ANGLE in enumerate(self.angles):
                EDIHEDRAL2 = PK_IDIVF7[1] * (1 + math.cos(math.radians(PN7[1] * ANGLE - PHASE7[1])))
                EDIHEDRAL3 = PK_IDIVF7[2] * (1 + math.cos(math.radians(PN7[2] * ANGLE - PHASE7[2])))
                EDIHEDRAL4 = PK_IDIVF7[3] * (1 + math.cos(math.radians(PN7[3] * ANGLE - PHASE7[3])))
                EDIHEDRAL5 = PK_IDIVF7[4] * (1 + math.cos(math.radians(PN7[4] * ANGLE - PHASE7[4])))
                EDIHEDRAL6 = PK_IDIVF7[5] * (1 + math.cos(math.radians(PN7[5] * ANGLE - PHASE7[5])))
                EDIHEDRAL7 = PK_IDIVF7[6] * (1 + math.cos(math.radians(PN7[6] * ANGLE - PHASE7[6])))
                enervals.append(EDIHEDRAL2 + EDIHEDRAL3 + EDIHEDRAL4 + EDIHEDRAL5 + EDIHEDRAL6 + EDIHEDRAL7+ self.mm[i])

        else:
            print("ERROR: nfunction=%s. Choose a value between 1 and 7"%(self.functions), file=sys.stdout , flush=True)
            
            
        enervals = np.array(enervals)
        enervals = enervals - min(enervals)    
        
        return dict_params,enervals
        
        
        
