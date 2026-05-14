import pennylane as qml
import torch
import torch.nn as nn

class VQC(nn.Module):
    """
    Variational Quantum Classifier
    """
    def __init__(self, n_qubits, n_layers):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        self.dev = qml.device("lightning.qubit", wires=n_qubits)

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}

        @qml.qnode(self.dev, interface="torch", diff_method="adjoint")
        def circuit(inputs, weights):
            # Angle encoding
            for i in range(n_qubits):
                qml.RY(inputs[i], wires=i)

            # Variational layers
            for l in range(n_layers):
                for i in range(n_qubits):
                    qml.Rot(
                        weights[l, i, 0],
                        weights[l, i, 1],
                        weights[l, i, 2],
                        wires=i,
                    )
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])

            return qml.expval(qml.PauliZ(0))

        self.circuit = circuit
        self.weights = nn.Parameter(
            torch.randn(n_layers, n_qubits, 3)
        )

    def forward(self, x):
        # Adjoint diff requires expval, so we convert expectation to props
        # Z expectation is in [-1, 1] (P(0) -> 1, P(1) -> -1)
        z_exp = self.circuit(x, self.weights)
        p0 = (1 + z_exp) / 2
        p1 = (1 - z_exp) / 2
        return torch.stack([p0, p1])
