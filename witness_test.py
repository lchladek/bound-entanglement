import numpy as np
from qiskit.quantum_info import DensityMatrix, Statevector, Pauli
from scipy.optimize import minimize


'''
Creates the entanglement witness for the Smolin state using numerical approximation.

step: step size for the grid search, smaller values yield better approximations but take longer

returns: the entanglement witness.
'''
def numericallly_create_witness(step=0.5):
    max_exp = -np.inf
    ket0, ket1 = Statevector.from_label('0'), Statevector.from_label('1')
    pauliz = Pauli("Z").tensor(Pauli("Z")).tensor(Pauli("Z")).tensor(Pauli("Z"))
    paulix = Pauli("X").tensor(Pauli("X")).tensor(Pauli("X")).tensor(Pauli("X"))

    for a1 in np.arange(0, 1 + step, step):
        for b1 in np.arange(0, 1 + step, step):
            for c1 in np.arange(0, 1.0 + step, step):
                for d1 in np.arange(0, 1.0 + step, step):
                    a2 = np.sqrt(1 - a1**2)
                    b2 = np.sqrt(1 - b1**2)
                    c2 = np.sqrt(1 - c1**2)
                    d2 = np.sqrt(1 - d1**2)

                    psi1 = a1 * ket0 + a2 * ket1
                    psi2 = b1 * ket0 + b2 * ket1
                    psi3 = c1 * ket0 + c2 * ket1
                    psi4 = d1 * ket0 + d2 * ket1

                    combined = psi1.tensor(psi2).tensor(psi3).tensor(psi4)
                    paulixz = paulix.to_matrix() + pauliz.to_matrix()
                    max_exp = max(max_exp, combined.expectation_value(paulixz))

    xdotz = (paulix.dot(pauliz)).to_matrix()
    witness = max_exp * np.identity(16) - paulix.to_matrix() - pauliz.to_matrix() - xdotz
    return witness


"""
Entanglement witness test for the Smolin state.

rho: the density matrix (Smolin) to test

returns: the expected value of the witness operator on the state (negative means entangled).
"""
def witness_test_smolin(rho: DensityMatrix):
    return np.real(np.trace(numericallly_create_witness().dot(rho.data)))

'''
Creates an entanglement witness for the ABLS state.

returns: the entanglement witness.
'''
def create_abls_witness(a=0.5, b=0.7, c=0.9):
    # Define Pauli matrices
    sigma_x = np.array([[0, 1], [1, 0]])
    sigma_y = np.array([[0, -1j], [1j, 0]])
    sigma_z = np.array([[1, 0], [0, -1]])
    I = np.eye(2)
    
    # Define computational basis states for 3 qubits
    states = {}
    for i in range(8):
        state_vec = np.zeros(8)
        state_vec[i] = 1
        states[format(i, '03b')] = state_vec
    
    # Build the \widetilde{W} operator from Eq. (15)
    W_tilde = np.zeros((8, 8), dtype=complex)
    
    # Diagonal terms
    W_tilde += 0.5 * (np.outer(states['000'], states['000']) + 
                      np.outer(states['111'], states['111']))
    
    W_tilde += (1/(1+c**2)) * (c**2 * np.outer(states['100'], states['100']) + 
                               np.outer(states['011'], states['011']))
    
    W_tilde += (1/(1+b**2)) * (np.outer(states['010'], states['010']) + 
                               b**2 * np.outer(states['101'], states['101']))
    
    W_tilde += (1/(1+a**2)) * (np.outer(states['001'], states['001']) + 
                               a**2 * np.outer(states['110'], states['110']))
    
    # Off-diagonal terms
    coeff = -(0.5 + c/(1+c**2) + b/(1+b**2) + a/(1+a**2))
    off_diag = (np.outer(states['000'], states['111']) + 
                np.outer(states['111'], states['000']))
    W_tilde += coeff * off_diag
    
    # Make sure W_tilde is Hermitian (remove small imaginary parts from numerical errors)
    W_tilde = 0.5 * (W_tilde + W_tilde.conj().T)
    
    def product_state(theta_phi):
        """Create a product state |e,f,g⟩ from angles"""
        theta_e, phi_e, theta_f, phi_f, theta_g, phi_g = theta_phi
        
        # Single qubit states
        e = np.array([np.cos(theta_e), np.exp(1j*phi_e) * np.sin(theta_e)])
        f = np.array([np.cos(theta_f), np.exp(1j*phi_f) * np.sin(theta_f)])
        g = np.array([np.cos(theta_g), np.exp(1j*phi_g) * np.sin(theta_g)])
        
        # Tensor product
        state = np.kron(np.kron(e, f), g)
        return state
    
    def expectation_value(theta_phi):
        """Calculate ⟨e,f,g|W̃|e,f,g⟩"""
        state = product_state(theta_phi)
        exp_val = state.conj().T @ W_tilde @ state
        return np.real(exp_val)  # Should be real due to Hermiticity
    
    # Find minimum expectation value (epsilon)
    print("Finding minimum expectation value (epsilon)...")
    
    # Try multiple initial guesses
    best_epsilon = float('inf')
    best_params = None
    
    # Grid search for good initial points
    for theta_e in [0, np.pi/4, np.pi/2]:
        for theta_f in [0, np.pi/4, np.pi/2]:
            for theta_g in [0, np.pi/4, np.pi/2]:
                initial_guess = [theta_e, 0, theta_f, 0, theta_g, 0]
                
                result = minimize(expectation_value, initial_guess, 
                                bounds=[(0, np.pi)]*3 + [(0, 2*np.pi)]*3,
                                method='L-BFGS-B')
                
                if result.fun < best_epsilon:
                    best_epsilon = result.fun
                    best_params = result.x
    
    epsilon = best_epsilon
    
    print(f"Parameters: a={a}, b={b}, c={c}")
    print(f"Minimum expectation value ε = {epsilon:.6f}")
    
    # Calculate the witness expectation value for the target state
    # For the bound entangled state ρ_bound, we expect Tr(Wρ_bound) < 0
    
    # Construct the witness operator
    I_8 = np.eye(8)
    W_operator = W_tilde - epsilon * I_8
    
    print(f"\nWitness operator constructed:")
    print(f"W = W̃ - {epsilon:.6f} I")
    
    # For experimental detection: if Tr(Wρ) < 0, state is entangled
    return W_operator


"""
Creates an entanglement witness for the ABLS state and checks whether the given state is detected by it.

rho: the density matrix (ABLS) to test
abls_witness: the entanglement witness operator constructed using create_abls_witness()

returns: the expected value of the witness operator on the state (negative means entangled).
"""
def witness_test_abls(rho: DensityMatrix, abls_witness):
    return np.real(np.trace(abls_witness @ (rho.data)))
    

import unittest
class TestWitnessTest(unittest.TestCase):

    def test_smolin_state(self):
        
        bell_phi_plus = Statevector.from_label('00') + Statevector.from_label('11')
        bell_phi_plus = bell_phi_plus / np.sqrt(2)
        bell_phi_minus = Statevector.from_label('00') - Statevector.from_label('11')
        bell_phi_minus = bell_phi_minus / np.sqrt(2)
        bell_psi_plus = Statevector.from_label('01') + Statevector.from_label('10')
        bell_psi_plus = bell_psi_plus / np.sqrt(2)
        bell_psi_minus = Statevector.from_label('01') - Statevector.from_label('10')
        bell_psi_minus = bell_psi_minus / np.sqrt(2)

        rho_phi_plus = DensityMatrix(bell_phi_plus)
        rho_phi_minus = DensityMatrix(bell_phi_minus)
        rho_psi_plus = DensityMatrix(bell_psi_plus)
        rho_psi_minus = DensityMatrix(bell_psi_minus)

        rho1 = rho_phi_plus.tensor(rho_phi_plus)
        rho2 = rho_phi_minus.tensor(rho_phi_minus)
        rho3 = rho_psi_plus.tensor(rho_psi_plus)
        rho4 = rho_psi_minus.tensor(rho_psi_minus)

        rho = (rho1 + rho2 + rho3 + rho4) / 4
        self.assertLess(witness_test_smolin(rho), 0)


    def test_abls_state(self):
        a, b, c = 0.5, 0.7, 0.9 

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

        self.assertLess(witness_test_abls(DensityMatrix(rho), create_abls_witness()), 0)

    def test_separable_state_for_smolin(self):
        zero = Statevector.from_label('0')
        one = Statevector.from_label('1')
        plus = Statevector.from_label('+')

        psi = zero.tensor(one).tensor(plus).tensor(zero)
        rho = DensityMatrix(psi)

        self.assertGreaterEqual(witness_test_smolin(rho), 0)
    
    def test_separable_state_for_general(self):
        zero = Statevector.from_label('0')
        one = Statevector.from_label('1')
        plus = Statevector.from_label('+')

        psi = zero.tensor(one).tensor(plus)
        rho = DensityMatrix(psi)

        self.assertGreaterEqual(witness_test_abls(rho, create_abls_witness()), 0)


if __name__ == '__main__':
    unittest.main()
