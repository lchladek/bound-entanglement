from qiskit import QuantumCircuit, transpile
import numpy as np
from qiskit.circuit.library import StatePreparation, MCXGate
from qiskit.transpiler import CouplingMap


def generate_ABLS_circuit(a, b, c, transpiled=True):
    N = 2 + a + b + c + 1/a + 1/b + 1/c

    # State |ψ_bound> amplitudes
    amps = np.array([
        1, np.sqrt(a), np.sqrt(b), np.sqrt(c),
        1/np.sqrt(c), 1/np.sqrt(b), 1/np.sqrt(a), 1
    ], dtype=complex) / np.sqrt(N)


    # Step 1: Initialize the first three qubits with the desired state |ψ_bound>

    prep = StatePreparation(amps)

    # Step 2: Copy the state of the first three qubits to the last three ancillas using CNOTs
    qc = QuantumCircuit(6, 3, name="ABLS circuit") # 6 qubit circuit: 3 ancillas and 3 main qubits
    qc.append(prep, [0,1,2])
    qc.cx(0, 3)
    qc.cx(1, 4)
    qc.cx(2, 5)

    # Step 3: Apply CNOTs between ancillas 
    qc.cx(3, 4)  
    qc.cx(3, 5)  

    # Step 4: Apply the 3-Toffoli gate 
    control = [0, 1, 2]
    target = 3
    qc.append(MCXGate(num_ctrl_qubits=len(control)), control + [target])  # multi-controlled Toffoli

    # The complete circuit has to be transpiled to fit the hardware architecture
    edges = [
        (0,2),(2,0),
        (0,3),(3,0),
        (2,5),(5,2),
        (5,3),(3,5),
        (3,1),(1,3),
        (3,6),(6,3),
        (1,4),(4,1),
        (6,4),(4,6)
    ]
    coupling = CouplingMap(edges)

    if transpiled:
        qc_mapped = transpile(qc, coupling_map=coupling, basis_gates=['rx','ry','rz','cx'], optimization_level=3)
        return qc_mapped
    else:
        return qc