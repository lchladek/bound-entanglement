from ppt_test import *
from noise_evaluation import *
from witness_test import create_abls_witness, witness_test_abls
from qiskit import QuantumCircuit
from qiskit_aer.noise import *
from matplotlib import pyplot as plt
from datetime import datetime
from os import mkdir
from abls_circuit import generate_ABLS_circuit
import csv
from noise_model import *



### THEORETICAL ABLS STATE

a, b, c = 0.5, 0.7, 0.9  # (a,b,c > 0, ab != c)

def rho_ABLS(a, b, c):

    N = 2 + a + b + c + 1/a + 1/b + 1/c

    M = np.array([
        [1, 0, 0, 0, 0, 0, 0, 1],
        [0, a, 0, 0, 0, 0, 0, 0],
        [0, 0, b, 0, 0, 0, 0, 0],
        [0, 0, 0, c, 0, 0, 0, 0],
        [0, 0, 0, 0, 1/c, 0, 0, 0],
        [0, 0, 0, 0, 0, 1/b, 0, 0],
        [0, 0, 0, 0, 0, 0, 1/a, 0],
        [1, 0, 0, 0, 0, 0, 0, 1]
    ], dtype=float) 

    rho = M / N

    return DensityMatrix(rho)


expected_rho = rho_ABLS(a, b, c)


#### DEFINE SEPARABILITY MEASURES


fidelity = SeparabilityMeasure(lambda rho: qi.state_fidelity(rho, expected_rho), name="State fidelity")

ppt_01 = SeparabilityMeasure(ppt_min_eigenvalue, "PPT AB|C", [[0,1]])
ppt_12 = SeparabilityMeasure(ppt_min_eigenvalue, "PPT A|BC", [[1,2]])
ppt_02 = SeparabilityMeasure(ppt_min_eigenvalue, "PPT AC|B", [[0,2]])
ppts = [ppt_01, ppt_12, ppt_02]

witness_operator = create_abls_witness()
witness = SeparabilityMeasure(witness_test_abls, "Witness", additional_args=[witness_operator])

#### THE CIRCUIT

qc = generate_ABLS_circuit(a, b, c, transpiled=True)


qubit_indices = qc.layout.final_index_layout()[0:3]

print(qc)
print("Final qubits: "+str(qubit_indices))

qc.save_density_matrix(qubit_indices, label='rho')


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
folder = "result_abls_"+date+"/"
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

