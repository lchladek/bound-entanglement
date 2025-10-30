from ppt_test import *
from noise_evaluation import *
from witness_test import witness_test_smolin
from qiskit import QuantumCircuit
from qiskit_aer.noise import *
from qiskit.visualization import plot_state_city
from qiskit.quantum_info import partial_trace
from matplotlib import pyplot as plt
from datetime import datetime
from os import mkdir
import csv
from noise_model import *

### THEORETICAL SMOLIN STATE

expected_rho = qi.DensityMatrix(np.array([ 
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1] 
])/8, dims=(2, 2, 2, 2))



#### DEFINE SEPARABILITY MEASURES


fidelity = SeparabilityMeasure(lambda rho: qi.state_fidelity(rho, expected_rho), name="State fidelity")

smolin_ppt_0 = SeparabilityMeasure(ppt_min_eigenvalue, "PPT A|BCD", [[0]])
smolin_ppt_1 = SeparabilityMeasure(ppt_min_eigenvalue, "PPT B|ACD", [[1]])
smolin_ppt_01 = SeparabilityMeasure(ppt_min_eigenvalue, "PPT AB|CD", [[0, 1]])
smolin_ppt_02 = SeparabilityMeasure(ppt_min_eigenvalue, "PPT AC|BD", [[0, 2]])
smolin_ppt_03 = SeparabilityMeasure(ppt_min_eigenvalue, "PPT AD|BC", [[0, 3]])
smolin_ppt_13 = SeparabilityMeasure(ppt_min_eigenvalue, "PPT BD|AC", [[1, 3]])
ppts = [smolin_ppt_0, smolin_ppt_1, smolin_ppt_01, smolin_ppt_02, smolin_ppt_03, smolin_ppt_13]

witness = SeparabilityMeasure(witness_test_smolin, "Witness")

#### THE CIRCUIT

qc = QuantumCircuit(7, 4)

qc.h(3)
qc.cx(3, 5)
qc.cx(3, 1)
qc.cx(3, 6)
qc.h(0)
qc.cx(3, 0)
qc.cx(0, 3)
qc.cx(3, 1)
qc.h(4)
qc.cx(4, 1)
qc.cx(4, 6)

qc.save_density_matrix([0, 6, 1, 5], label='rho')


steps=101

measures = ppts + [witness, fidelity]
result = noise_evaluation(qc,
                 model_generator=starmon_real_scale_both,
                 measures=measures,
                 shots=1024,
                 steps=steps,
                 scale_from=0, scale_to=5)

result.print_separability_measures()

date = str(datetime.today())
folder = "result_smolin_"+date+"/"
mkdir(folder)
with open(folder+"params1q.csv", "x") as f:
    csvw = csv.writer(f)
    csvw.writerow(tab1_headers)
    for r in tab1_data:
        csvw.writerow(r)
with open(folder+"params2q.csv", "x") as f:
    csvw = csv.writer(f)
    csvw.writerow(tab2_headers)
    for r in tab2_data:
        csvw.writerow(r)

# plot PPT eigenvalues
result.export_plot_separability_measures(folder+"noisy_ppt.pdf", range(len(ppts)))
# plot witness vs fidelity
result.export_plot_separability_measures(folder+"noisy_witness.pdf", [len(ppts)], len(measures)-1)
# plot witness vs fidelity
result.export_plot_separability_measures(folder+"noisy_witness2.pdf", [len(ppts)])
mkdir(folder+"anim/")
result.export_animation(path=folder+"anim/", step=5)
