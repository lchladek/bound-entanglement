from ppt_test import *
from noise_evaluation import *
from qiskit_aer.noise import *

# Instruction times (in nanoseconds)
# Data from the scheduler for Starmon-7 (via Quantum Inspire)
# https://www.quantum-inspire.com/kbase/starmon-7-operational-specifics/

time_1q = 20  # 1-qubit gate
time_cx = 60  # CNOT
time_measure = 1_000 # 1 microsecond

cx_pairs = [(0, 2), (0, 3), (1, 3), (1, 4), (2, 5), (3, 5), (3, 6), (4, 6)]
qubits = 7


def thermal_relaxation_error_cx(T1s_ns, T2s_ns, i, j):
    thermal_i = an.thermal_relaxation_error(T1s_ns[i], T2s_ns[i], time_cx)
    thermal_j = an.thermal_relaxation_error(T1s_ns[j], T2s_ns[j], time_cx)
    return thermal_i.tensor(thermal_j)

def estimate_1q_unexplained_error(T1s_ns, T2s_ns, fidelities, instruction_time_ns):
    probs = []
    for i in range(qubits):
        fidelity = fidelities[i]
        thermal_error = an.thermal_relaxation_error(T1s_ns[i], T2s_ns[i], instruction_time_ns)
        thermal_fid = qi.average_gate_fidelity(thermal_error)
        unexplained_error_prob = thermal_fid - fidelity
        if unexplained_error_prob < 0:
            probs.append(0)
        else:
            probs.append(unexplained_error_prob)
    return np.array(probs)

def estimate_cx_unexplained_error(T1s_ns, T2s_ns, CX_fidelities):
    probs = []
    for pair_index in range(len(cx_pairs)):
        i, j = cx_pairs[pair_index]
        fidelity = CX_fidelities[pair_index]
        thermal_error = thermal_relaxation_error_cx(T1s_ns, T2s_ns, i, j)
        thermal_fid = qi.average_gate_fidelity(thermal_error)
        unexplained_error_prob = thermal_fid - fidelity
        if unexplained_error_prob < 0:
            probs.append(0)
        else:
            probs.append(unexplained_error_prob)
    return np.array(probs)


def create_noise_model(T1s_ns, T2s_ns, readout_err_probs, sq_depol_err_probs, cx_depol_err_probs):

    model = an.NoiseModel();
    for i in range(qubits):
        t1 = T1s_ns[i]
        t2 = T2s_ns[i]
        depol_err_prob = sq_depol_err_probs[i]
        readout_err_prob = readout_err_probs[i]

        model.add_quantum_error(
                an.thermal_relaxation_error(t1, t2, time_measure).compose(
                        an.pauli_error([("X", readout_err_prob), ("I", 1-readout_err_prob)])
                    ), "measure", [i])
        # in qiskit: u1 is virtual, u2 is 1x 90deg gate, u3 is 2x
        model.add_quantum_error(
                an.thermal_relaxation_error(t1, t2, time_1q).compose(
                        an.depolarizing_error(depol_err_prob, 1)
                    ), "u2", [i])
        model.add_quantum_error(
                an.thermal_relaxation_error(t1, t2, time_1q * 2).compose(
                        an.depolarizing_error(depol_err_prob, 1)
                    ).compose(
                        an.depolarizing_error(depol_err_prob, 1)
                    ), "u3", [i])
    for pair_index in range(len(cx_pairs)):
        i, j = cx_pairs[pair_index]
        model.add_quantum_error(
            thermal_relaxation_error_cx(T1s_ns, T2s_ns, i, j).compose(
                an.depolarizing_error(cx_depol_err_probs[pair_index], 2)
            ), "cx", [i, j])
        model.add_quantum_error(
            thermal_relaxation_error_cx(T1s_ns, T2s_ns, j, i).compose(
                an.depolarizing_error(cx_depol_err_probs[pair_index], 2)
            ), "cx", [j, i])
    return model





# data from https://dicarlolab.tudelft.nl/Starmon7_performance.html
# Single-qubit thermal relaxation times (x1000 to convert microseconds to nanoseconds)
T1s_starmon_20251022_1740 = np.array([23.2, 24.4, 19.6, 23.0, 42.0, 42.1, 34.7]) * 1000
T2s_starmon_20251022_1740 = np.array([37.4, 43.2, 35.5, 25.9, 51.9, 10.9, 34.5]) * 1000
# Single-qubit benchmark fidelities (gates, init, and measurement)
F_1QRB_starmon_20251022_1740 = np.array([ 99.9,  99.9,  99.9,  99.9,  99.6, 100.0,  99.9]) / 100
F_init_starmon_20251022_1740 = np.array([100.0, 100.0, 100.0,  99.9, 100.0,  99.9,  99.3]) / 100
F_ssro_starmon_20251022_1740 = np.array([ 98.2,  97.9,  99.3,  99.1,  99.5,  98.9,  97.7]) / 100
# 2-qubit gate fidelities (for the pairs defined in qubit_pairs)
F_2QRB_starmon_20251022_1740 = np.array([98.4, 97.0, 99.6, 99.6, 97.2, 95.2, 85.8, 95.9]) / 100

p_other_error_1q =  estimate_1q_unexplained_error(T1s_starmon_20251022_1740,
                                                         T2s_starmon_20251022_1740,
                                                         F_1QRB_starmon_20251022_1740,
                                                         time_1q)
p_other_error_ro =  estimate_1q_unexplained_error(T1s_starmon_20251022_1740,
                                                         T2s_starmon_20251022_1740,
                                                         F_ssro_starmon_20251022_1740,
                                                         time_measure)
p_other_error_cx =  estimate_cx_unexplained_error(T1s_starmon_20251022_1740,
                                                         T2s_starmon_20251022_1740,
                                                         F_2QRB_starmon_20251022_1740)

tab1_data = \
    [["T1 (us)"] + [T1s_starmon_20251022_1740[i] / 1000 for i in range(qubits)],
     ["T2 (us)"] + [T2s_starmon_20251022_1740[i] / 1000 for i in range(qubits)],
     ["F_1QRB"] + [F_1QRB_starmon_20251022_1740[i] for i in range(qubits)],
     ["F_init"] + [F_init_starmon_20251022_1740[i] for i in range(qubits)],
     ["F_ssro"] + [F_ssro_starmon_20251022_1740[i] for i in range(qubits)],
     ["~P of non-thermal 1Q err"] + [p_other_error_1q[i] for i in range(qubits)],
     ["~P of non-thermal ro err"] + [p_other_error_ro[i] for i in range(qubits)]]
tab1_headers=["qubit"] + ["q"+str(i) for i in range(qubits)]
tab2_data = \
     [["F_2QRB"] + [F_2QRB_starmon_20251022_1740[i] for i in range(len(cx_pairs))],
     ["~P of non-thermal cx err"] + [p_other_error_cx[i] for i in range(len(cx_pairs))]]
tab2_headers=["qubit pair"] + [str(x) for x in cx_pairs]



def starmon_real_scale_nonthermal(fac):
    return create_noise_model(T1s_starmon_20251022_1740,
                              T2s_starmon_20251022_1740,
                              fac * p_other_error_ro,
                              fac * p_other_error_1q,
                              fac * p_other_error_cx)

def starmon_real_scale_both(fac):
    return create_noise_model(T1s_starmon_20251022_1740 / np.pow(fac, 2),
                              T2s_starmon_20251022_1740 / np.pow(fac, 2),
                              (fac) * p_other_error_ro,
                              (fac) * p_other_error_1q,
                              (fac) * p_other_error_cx)

def symm_thermal(fac):
    return create_noise_model(np.repeat(1_000, 7) / fac,
                              np.repeat(1_000, 7) / fac,
                              fac * np.repeat(0.01, 7),
                              fac * np.repeat(0.01, 7),
                              fac * np.repeat(0.08, 8))

def asymm_thermal(fac):
    return create_noise_model(np.array([600, 600, 200, 600, 600, 200, 600]) / fac,
                              np.array([900, 900, 400, 900, 900, 400, 900]) / fac,
                              np.zeros(7), np.zeros(7), np.zeros(8))
