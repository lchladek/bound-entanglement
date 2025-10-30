import numpy as np
from qiskit.quantum_info import DensityMatrix, Statevector

'''
PPT test for a density matrix (Peres-Horodecki) 

matrix:             the state to test
transpose_qubits:   qubits to transpose (e.g. [0, 1] for the first two)

returns:            True if PPT (inconclusive), False if NPT (entangled!)

This test performs a partial transpose (transposing only the selected qubits
in the density matrix) and checks for negative eigenvalues.
The transpose_qubits select the cut: e.g. [0] for A|BCD, [0, 1] for AB|CD/

If negative eigenvalues are present, the state is entangled (returns False / NPT)
If all are positive (True / PPT), the test is inconclusive and must be complemented
with a PPT test on other cuts and (for d>6 dimensions) an entanglement witness.
'''
def ppt_test(density_matrix, transpose_qubits):
    print(transpose_qubits)

    rho_pt = density_matrix.partial_transpose(transpose_qubits)
    eigenvalues = np.linalg.eigvals(rho_pt.data)

    # take the lowest real part of all eigenvalues
    min_eigenvalue = np.min(eigenvalues.real)
    
    # Check if all eigenvalues are non-negative (within numerical tolerance)
    tolerance = 1e-10
    is_ppt = min_eigenvalue >= -tolerance
    
    return is_ppt

def ppt_min_eigenvalue(density_matrix, transpose_qubits):

    rho_pt = density_matrix.partial_transpose(transpose_qubits)
    eigenvalues = np.linalg.eigvals(rho_pt.data)

    # take the lowest real part of all eigenvalues
    min_eigenvalue = np.min(eigenvalues.real)
    
    # Check if all eigenvalues are non-negative (within numerical tolerance)
    return min_eigenvalue


import unittest
class TestPPTTest(unittest.TestCase):

    def test_bell_state(self):
        
        rho = DensityMatrix(np.array([
            [1, 0, 0, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 1]
        ]) / np.sqrt(2))


        self.assertFalse(ppt_test(rho, [0]))

if __name__ == '__main__':
    unittest.main()
