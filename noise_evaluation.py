import numpy as np
import qiskit 
import qiskit.quantum_info as qi
import qiskit.visualization as qv
import qiskit_aer as aer
import qiskit_aer.noise as an
import matplotlib.pyplot as plt
import progress.bar as pbar
from tabulate import tabulate
import matplotlib.pyplot as plt
import cirq
import matplotlib.cm as cm


class SeparabilityMeasure:

    def perform_test(self, result): 
        data = result.data()[self.data_name]
        evalStr = "self.function(data"
        for i in range(len(self.additional_args)):
            evalStr += ", self.additional_args["+str(i)+"]"
        evalStr += ")"
        return eval(evalStr)

    def __init__(self, function, name=None, additional_args=[], data_name='rho'):

        self.function = function
        if name is None:
            self.name = function.__name__
        else:
            self.name = name
        self.additional_args = additional_args
        self.data_name = data_name

from ppt_test import ppt_test as ppt_test_function


class NoiseTestResult:

    def __init__(self, scales: np.typing.ArrayLike,
                 separability_measures: list[SeparabilityMeasure],
                 separability_data,
                 results):
        
        self.scales = scales
        self.separability_measures = separability_measures
        self.separability_data = separability_data
        self.results = results

    def export_animation(self, traceout_qubits=[], title="Noise model", path="anim/", data_name="rho", step=1):

        plt.rcParams.update({
            'font.family': 'serif',
            'font.size': 10,
            'axes.labelsize': 14,
            'axes.titlesize': 15,
            'legend.fontsize': 12,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'axes.linewidth': 1.1,
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            'xtick.major.size': 5,
            'ytick.major.size': 5,
        })
        
        bar = pbar.Bar('Exporting animation to '+path, max=len(self.scales)//step)
        for i in range(0, len(self.scales), step):
            scale = self.scales[i]
            label = title+" x "+str(scale)
            rho = self.results[i].data()[data_name]
            if len(traceout_qubits) > 0:
                matrix = partial_trace(state=rho, qargs=traceout_qubits)
            else:
                matrix = rho

            plt.rcParams.update({
                'font.family': 'serif',
                'font.size': 12,
                'axes.labelsize': 14,
                'axes.titlesize': 15,
                'legend.fontsize': 12,
                'xtick.labelsize': 10,
                'ytick.labelsize': 10,
                'axes.linewidth': 1.1,
                'xtick.direction': 'in',
                'ytick.direction': 'in',
                'xtick.major.size': 5,
                'ytick.major.size': 5,
            })
            
            fig = plt.figure(figsize=(6, 6))
            ax = fig.add_subplot(111, projection='3d')
            ax.set_box_aspect([3, 3, 1])
            
            n = matrix.shape[0]
            _x = np.arange(n)
            _y = np.arange(n)
            _xx, _yy = np.meshgrid(_x, _y)
            x, y = _xx.ravel(), _yy.ravel()
            z = np.zeros_like(x)
            dx = dy = 0.8
            dz = matrix.ravel()
            
            # Paleta elegante
            cmap = cm.get_cmap('Blues')
            colors = cmap(np.abs(dz) / np.max(np.abs(dz)))
            
            # Dibujar las barras
            ax.bar3d(x, y, z, dx, dy, dz, color=colors, edgecolor='none', shade=True)
            
            # Etiquetas de ejes
            num_qubits = int(np.log2(n))
            states = [f"{i:0{num_qubits}b}" for i in range(n)]
            
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(states, rotation=90, fontsize=14)
            ax.set_yticklabels(states, fontsize=14)
            
            ax.set_zlabel(r'$|\rho_{ij}|$', labelpad=16,fontsize=16)
            ax.tick_params(axis='z', labelsize=14)
            
            # Fondo blanco
            ax.set_facecolor('white')
            fig.patch.set_facecolor('white')
            
            # Ángulo visual elegante
            ax.view_init(elev=26, azim=-28)
            
            plt.savefig(path+'out'+str(i)+'.png')
            plt.clf()
            bar.next()
        bar.finish()

    def print_separability_measures(self, csv_name=None):
        
        print("Printing table...")
        data = [[self.scales[s]] + [self.separability_data[m][s] for m in range(len(self.separability_measures))] for s in range(len(self.scales))]
        headers=(["Scale"] + [measure.name for measure in self.separability_measures])
        if csv_name is not None:
            with open(csv_name, "x") as f:
                csvw = csv.writer(f)
                csvw.writerow(headers)
                for r in data:
                    csvw.writerow(r)
 
        print(tabulate(data, headers=headers))


    def export_plot_separability_measures(self, filename="separability.pdf", measure_indices=None, xaxis_index=None):
       
        plt.rcParams.update({
            'font.family': 'serif',
            'font.size': 10,
            'axes.labelsize': 14,
            'axes.titlesize': 15,
            'legend.fontsize': 12,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'axes.linewidth': 1.1,
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            'xtick.major.size': 5,
            'ytick.major.size': 5,
        })
         


        if xaxis_index is None:
            x = self.scales
            xlab = "Noise coefficient"
        else:
            x = self.separability_data[xaxis_index]
            xlab = self.separability_measures[xaxis_index].name
        if measure_indices is None:
            measure_indices = range(len(self.separability_measures))
        bar = pbar.Bar('Plotting '+filename, max=len(measure_indices))
        for m in measure_indices:
            measure = self.separability_measures[m]
            data = self.separability_data[m]
            plt.plot(x, data, label=measure.name)
            bar.next()
        bar.finish()
        plt.xlabel(xlab)
        plt.legend()
        plt.savefig(filename)
        plt.clf()


'''
'Scales' the probability of the QuantumError object by the given factor,
adding an identity case where no error occurs with P = (1 - scale)
A QuantumError class defines the possible outcomes of an error in a certain
situation, for example after every 2-qubit gate. 

error: a QuantumError class converted using .to_dict()
scale: the probability coefficient, 0 <= scale <= 1
'''
def scale_quantum_error_dict(error: dict, scale: float) -> dict:

    # get all qubit indices
    qubits = []
    for inst in error['instructions']:
        for gateset in inst:
            for qubit in gateset['qubits']:
                if qubit not in qubits:
                    qubits.append(qubit)

    # - multiply the probabilities of all other outcomes by 'scale'
    # - add the possibility of no error (identity gate) with p = (scale - 1)
    error['probabilities'] = np.append(
        np.multiply(error['probabilities'], scale),
        [1 - scale]
    )
    error['instructions'].append(
        [{'name': 'pauli', 'qubits': [q], 'params': "I"} for q in qubits]
    )

    return error
        

'''
'Scales' the probability of the NoiseModel object by the given factor,
making all errors proportionally less likely.

scale: the error probability coefficient, 0 <= scale <= 1
'''
def scale_noise_model(model: an.NoiseModel, scale: float) -> an.NoiseModel:
        
    model_dict = model.to_dict()
    errors: list[dict] = model_dict['errors']
    scaled_errors = []

    # go through the QuantumError objects and scale them
    # this includes all-qubit, local, readout errors, etc.
    for err in errors:
        scaled_errors.append(
            scale_quantum_error_dict(err, scale)
        )

    model_dict['errors'] = scaled_errors

    return an.NoiseModel.from_dict(model_dict)
       
'''

model_generator is a parameter that takes a float from 0 to 1 inclusive

'''
def noise_evaluation(qc: qiskit.QuantumCircuit,
               model_generator,
               measures: list[SeparabilityMeasure],
               shots=1024, 
               steps=101, scale_from=0.0, scale_to=1.0):

    scales = np.linspace(scale_from, scale_to, steps)
    results = []
    separability_data = [[] for measure in measures]

    bar = pbar.Bar('Simulating noisy density matrices', max=steps)

    for i in range(steps):
        scale = scales[i]
        bar.next()

        model = model_generator(scale)
        noise_backend = aer.AerSimulator(noise_model=model, method="density_matrix", shots=shots)

        # the circuit needs to be transpiled for the noisy gates
        circ_tnoise = qiskit.transpile(qc, noise_backend)

        # run
        noise_result = noise_backend.run(circ_tnoise).result()

        for i in range(len(measures)):
            separability_data[i].append(
                measures[i].perform_test(noise_result) 
            )

        results.append(noise_result)
    bar.finish()
    return NoiseTestResult(scales, measures, separability_data, results)

def noise_evaluation_scaled(qc: qiskit.QuantumCircuit,
               model: an.NoiseModel,
               measures: list[SeparabilityMeasure],
               shots=1024, 
               steps=101, scale_from=0.0, scale_to=1.0):

    scales = np.linspace(scale_from, scale_to, steps)
    results = []
    separability_data = [[] for measure in measures]

    bar = pbar.Bar('Simulating noisy density matrices', max=steps)

    for i in range(steps):
        scale = scales[i]
        bar.next()

        scaled_noise_model = scale_noise_model(model, scale)
        noise_backend = aer.AerSimulator(noise_model=scaled_noise_model, method="density_matrix", shots=shots)

        # the circuit needs to be transpiled for the noisy gates
        circ_tnoise = qiskit.transpile(qc, noise_backend)

        # run
        noise_result = noise_backend.run(circ_tnoise).result()

        for i in range(len(measures)):
            separability_data[i].append(
                measures[i].perform_test(noise_result) 
            )

        results.append(noise_result)
    bar.finish()
    return NoiseTestResult(scales, measures, separability_data, results)

import unittest
class NoiseEvaluationTest(unittest.TestCase):

    def test_scale_err_single_qubit(self):
        err = an.pauli_error([("X", 0.2), ("I", 0.8)])
        err_dict = err.to_dict()
        new_dict = scale_quantum_error_dict(err_dict, 0.74)
        new_err = an.QuantumError.from_dict(new_dict)
        # don't assert the contents, just that it parses correctly
        print(new_err)

    def test_scale_err_multi_qubit(self):
        bit_flip = an.pauli_error([('X', 0.1), ('I', 0.9)])
        phase_flip = an.pauli_error([('Z', 0.1), ('I', 0.9)])
        error2 = phase_flip.tensor(bit_flip)
        err_dict = error2.to_dict()
        new_dict = scale_quantum_error_dict(err_dict, 0.74)
        new_err = an.QuantumError.from_dict(new_dict)
        print(new_err)

    def test_scale_noise_model(self):
        # Example noise model taken from https://qiskit.github.io/qiskit-aer/tutorials/3_building_noise_models.html

        # T1 and T2 values for qubits 0-3
        T1s = np.random.normal(50e3, 10e3, 4) # Sampled from normal distribution mean 50 microsec
        T2s = np.random.normal(70e3, 10e3, 4)  # Sampled from normal distribution mean 50 microsec

        # Truncate random T2s <= T1s
        T2s = np.array([min(T2s[j], 2 * T1s[j]) for j in range(4)])

        # Instruction times (in nanoseconds)
        time_u1 = 0   # virtual gate
        time_u2 = 50  # (single X90 pulse)
        time_u3 = 100 # (two X90 pulses)
        time_cx = 300
        time_reset = 1000  # 1 microsecond
        time_measure = 1000 # 1 microsecond

        # QuantumError objects
        errors_reset = [an.thermal_relaxation_error(t1, t2, time_reset)
                        for t1, t2 in zip(T1s, T2s)]
        errors_measure = [an.thermal_relaxation_error(t1, t2, time_measure)
                        for t1, t2 in zip(T1s, T2s)]
        errors_u1  = [an.thermal_relaxation_error(t1, t2, time_u1)
                    for t1, t2 in zip(T1s, T2s)]
        errors_u2  = [an.thermal_relaxation_error(t1, t2, time_u2)
                    for t1, t2 in zip(T1s, T2s)]
        errors_u3  = [an.thermal_relaxation_error(t1, t2, time_u3)
                    for t1, t2 in zip(T1s, T2s)]
        errors_cx = [[an.thermal_relaxation_error(t1a, t2a, time_cx).expand(
                    an.thermal_relaxation_error(t1b, t2b, time_cx))
                    for t1a, t2a in zip(T1s, T2s)]
                    for t1b, t2b in zip(T1s, T2s)]

        # Add errors to noise model
        noise_thermal = an.NoiseModel()
        for j in range(4):
            noise_thermal.add_quantum_error(errors_reset[j], "reset", [j])
            noise_thermal.add_quantum_error(errors_measure[j], "measure", [j])
            noise_thermal.add_quantum_error(errors_u1[j], "u1", [j])
            noise_thermal.add_quantum_error(errors_u2[j], "u2", [j])
            noise_thermal.add_quantum_error(errors_u3[j], "u3", [j])
            for k in range(4):
                noise_thermal.add_quantum_error(errors_cx[j][k], "cx", [j, k])

        print(noise_thermal)
        scaled = scale_noise_model(noise_thermal, 0.2)
        print(scaled)



    

if __name__ == '__main__':
    unittest.main()
