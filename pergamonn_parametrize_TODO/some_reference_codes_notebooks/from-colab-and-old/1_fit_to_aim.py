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
import os
import numpy as np

# dihe_degree_360 = [d + 180 for d in dihe_degree]


with open("mm_rotprof.dat", "w") as a_file:
    for deg, row in zip(dihe_degree, energy_mm):
        # Formatting the output string
        line = f"{deg:.3f} {row[0]:.3f}\n"

        # Writing the formatted string to the file
        a_file.write(line)

with open("aimnet_rotprof.dat", "w") as a_file:
    for deg, row in zip(dihe_degree, aimnet_energies):
        # Formatting the output string
        line = f"{deg:.3f} {row:.3f}\n"

        # Writing the formatted string to the file
        a_file.write(line)

import argparse
import logging
import os
import numpy as np

# FileLogger class
class FileLogger:
    def __init__(self, file_name, mode='a'):
        self.file_name = file_name
        self.logger = logging.getLogger(__name__)
        self.set_up_file_logger(mode)

    def set_up_file_logger(self, mode):
        file_handler = logging.FileHandler(self.file_name, mode=mode)
        formatter = logging.Formatter('[%(levelname)s] %(message)s')
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

    def set_level(self, level):
        self.logger.setLevel(level)

    def debug(self, message, *args):
        self.logger.debug(message, *args)

    def info(self, message, *args):
        self.logger.info(message, *args)

    def warning(self, message, *args):
        self.logger.warning(message, *args)

    def error(self, message, *args):
        self.logger.error(message, *args)


# DataFileReader class
class DataFileReader:
    def __init__(self, file_name):
        self.file_name = file_name
        self.logger = logging.getLogger(__name__)

    def read_file(self):
        phis = []
        enes = []
        try:
            with open(self.file_name, 'r') as file:
                for line in file:
                    if line.startswith('#') or not line.strip():
                        continue  # Skip commented or empty lines
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            phi = float(parts[0])
                            ene = float(parts[1])
                            phis.append(phi)
                            enes.append(ene)
                            self.logger.debug("data line: %s", line.strip())
                        except ValueError as e:
                            self.logger.error("Invalid data format: %s", e)
            if len(phis) == 0:
                self.logger.error("No data found inside data file %s", self.file_name)
                return [], []
            return phis, enes
        except IOError as e:
            self.logger.error("Error reading file %s: %s", self.file_name, e)
            return [], []

# IniFileReader class
class IniFileReader:
    def __init__(self, file_name):
        self.file_name = file_name
        self.logger = logging.getLogger(__name__)

    def read_file(self, N):
        is_active = [0] * N
        pshift = [0] * N
        multiplicities = [0] * N
        phase_offsets = [0.0] * N

        try:
            with open(self.file_name, 'r') as file:
                nlines = 0
                for line in file:
                    if line.startswith('#') or not line.strip():
                        continue  # Skip commented or empty lines
                    parts = line.split()
                    if len(parts) >= 4:
                        try:
                            multi = int(parts[0])
                            phi_shift = int(parts[1])
                            phase_offset = float(parts[2])
                            active = int(parts[3])

                            if nlines < N:
                                multiplicities[nlines] = multi
                                pshift[nlines] = phi_shift
                                phase_offsets[nlines] = phase_offset
                                is_active[nlines] = active
                                nlines += 1
                            else:
                                break  # Stop reading if N lines are read

                            self.logger.debug("ini line: %s", line.strip())
                        except ValueError as e:
                            self.logger.error("Invalid data format: %s", e)
            if nlines != N:
                self.logger.error(f"Expected {N} lines in file, found {nlines}")
                return [], [], [], []

            num_active_coeffs = sum(is_active)
            if num_active_coeffs < 1:
                self.logger.error("There are no active coefficients")
                return [], [], [], []

            return multiplicities, pshift, phase_offsets, is_active
        except IOError as e:
            self.logger.error("Error reading file %s: %s", self.file_name, e)
            return [], [], [], []


pi = 3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679
SMALL_REAL = 1.0E-8

def m_prod(a, b, ndim):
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

def mv_prod(a, u, ndim):
    v = np.zeros(ndim)
    for i in range(ndim):
        sum = 0.0
        for j in range(ndim):
            sum += a[j * ndim + i] * u[j]
        v[i] = sum
    return v

def m_gjpdiag(a, ndim):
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
        if biga > -SMALL_REAL and biga < SMALL_REAL:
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

def fit_dihedral(num_active_coeffs, phis, ref_energies, mm_energies, weights, mult, pshift, phase_offset, is_active):
    nPTS = len(phis)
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
                        ph1 = (phis[m] - phase_offset[k]) / 360.0 * 2.0 * pi
                        ph2 = (phis[m] - phase_offset[l]) / 360.0 * 2.0 * pi
                        sum += weights[m] * (1.0 + pshift[k] * np.cos(mult[k] * ph1)) * \
                               (1.0 + pshift[l] * np.cos(mult[l] * ph2))
                    a[num_active_coeffs * (i - 1) + (j - 1)] = sum

            sum = 0.0
            for m in range(nPTS):
                ph = (phis[m] - phase_offset[k]) / 360.0 * 2.0 * pi
                sum += weights[m] * (1.0 + pshift[k] * np.cos(mult[k] * ph)) * (ref_energies[m] - mm_energies[m])
            b[i - 1] = sum

    for i in range(num_active_coeffs):
        for j in range(num_active_coeffs):
            atmp[N * i + j] = a[num_active_coeffs * i + j]

    # a, det = m_gjpdiag(a, num_active_coeffs)
    # if det == 0.0:
    #     print("Matrix inversion error, det = 0")
    #     return None, None

    a, det = m_gjpdiag(a, num_active_coeffs)
    # if det == 0.0:
    #     print("Warning: Singular matrix encountered. Using pseudo-inverse.")
    #     coeffs = np.dot(np.linalg.pinv(a.reshape(num_active_coeffs, num_active_coeffs)), b)
    # else:
    atmp2 = m_prod(atmp, a, num_active_coeffs)
    coeffs = mv_prod(a, b, num_active_coeffs)
    atmp2 = m_prod(atmp, a, num_active_coeffs)
    c = mv_prod(a, b, num_active_coeffs)
    cmod = mv_prod(a, b, num_active_coeffs)

    for m in range(num_active_coeffs):
        fittedcoeff[m] = c[m]

    for m in range(nPTS):
        sum1 = 0.0
        sum2 = 0.0
        i = 0
        for k in range(N):
            if is_active[k]:
                i += 1
                ph = (phis[m] - phase_offset[k]) / 360.0 * 2.0 * pi
                sum1 += c[i - 1] * (1.0 + pshift[k] * np.cos(mult[k] * ph))
                sum2 += cmod[i - 1] * (1.0 + pshift[k] * np.cos(mult[k] * ph))
        fittedcurve[m] = mm_energies[m] + sum1

    return fittedcurve, fittedcoeff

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

def calculate_rmse(predicted, actual):
    return np.sqrt(np.mean((predicted - actual) ** 2))

# Setting parameters directly (these would typically be command line arguments)
basedir = './'  # Directory to save the output files
logfile_name = os.path.join(basedir, 'output.log')  # Output filename
# ini_filename = 'inifile2.dat'  # Configuration file
ref_filename = 'aimnet_rotprof.dat'  # File with reference profile
mm_filename = 'mm_rotprof.dat'  # File with MM profile

# Define your parameters here
mult = [0, 1, 1, 2, 2, 3, 6]
pshift = [1, 1, 1, 1, 1, 1, 1]
phase_offsets = [0, 0, 120, 0, 120, 0, 0]
is_active = [1, 1, 1, 1, 1, 1, 1]  # Activate coefficients

run_sequences = [
    [3],
    [0, 3],
    [0, 3, 5],
    [0, 3, 5, 6],
    [0, 1, 3, 5, 6],
    [0, 1, 2, 3, 5, 6],
    [0, 1, 2, 3, 4, 5, 6]
]


# Setup logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# FileLogger setup and directory creation
if not create_dir(basedir):
    logger.error("Unable to create directory %s", basedir)

file_logger = FileLogger(logfile_name)
file_logger.set_level(logging.INFO)

# Process INI file
# ini_reader = IniFileReader(ini_filename)
# mult, pshift, phase_offsets, is_active = ini_reader.read_file(NUM_BAS_FCT)

# Calculate the number of active coefficients
num_active_coeffs = sum(is_active)

# Process reference file
ref_reader = DataFileReader(ref_filename)
ref_phis, ref_energies = ref_reader.read_file()

# Process MM file
mm_reader = DataFileReader(mm_filename)
mm_phis, mm_energies = mm_reader.read_file()

# Additional checks and computations
if len(ref_phis) != len(mm_phis):
    logger.error("Number of reference and MM points are not the same")
    # Handle the error as needed

# Adjust reference and MM energy profiles
minimum_ref_value = min(ref_energies)
minimum_mm_value = min(mm_energies)

if abs(minimum_ref_value) > SMALL_REAL:
    ref_energies = [ene - minimum_ref_value for ene in ref_energies]

if abs(minimum_mm_value) > SMALL_REAL:
    mm_energies = [ene - minimum_mm_value for ene in mm_energies]

# Fitting process
weights = [1.0] * len(ref_phis)  # Assuming equal weights for simplicity

fitted_curves = []
multiplicity_list = []
phase_offset_list = []
fitted_coefficients_list = []

for run_index, sequence in enumerate(run_sequences, start=1):
    # Select elements based on the current sequence
    selected_mult = [mult[i] for i in sequence]
    selected_pshift = [pshift[i] for i in sequence]
    selected_phase_offset = [phase_offsets[i] for i in sequence]
    selected_is_active = [1] * len(sequence)  # Activate all selected elements

    NCOEF = sum(selected_is_active)
    NUM_BAS_FCT = sum(selected_is_active)
    SMALL_REAL = 1.0E-8
    N = sum(selected_is_active)

    # Run the fitting function
    fitted_curve, fitted_coeff = fit_dihedral(
        len(sequence),
        ref_phis,
        ref_energies,
        mm_energies,
        weights,
        selected_mult,
        selected_pshift,
        selected_phase_offset,
        selected_is_active
    )
    fitted_curves.append(fitted_curve)

    # Write header line
    print("Multiplicity\tOffset\tCoefficient")

    # Write data
    for mult1, offset, coeff in zip(selected_mult, selected_phase_offset, fitted_coeff):
        print(f"{mult1}\t{offset}\t{coeff}")

    rmse = calculate_rmse(fitted_curve, ref_energies)
    print(f"RMSE for fitted curve {run_index}: {rmse}\n")

    # Save fitted_curve and fitted_coeff to files
    curve_file_name = f"fitted_curve_{run_index}.dat"
    coeff_file_name = f"fitted_coefficients_{run_index}.dat"

    # Save fitted curve
    with open(curve_file_name, 'w') as f_curve:
        for phi, energy in zip(ref_phis, fitted_curve):  # Assuming first fitted curve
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

