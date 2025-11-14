from geometric_scattering import SignalingNetwork, GeometricScattering, SignalingDynamics
import matplotlib.pyplot as plt
import numpy as np

def main():
    # Create a larger network
    network = SignalingNetwork(n_nodes=20, p=0.2)
    
    # Visualize the network
    network.visualize()
    
    # Create dynamics simulator with custom parameters
    dynamics_sim = SignalingDynamics(network)
    
    # Simulate for longer time
    dynamics = dynamics_sim.simulate(n_steps=100)
    
    # Create scattering transform with more scales
    scattering = GeometricScattering(scales=[0.1, 0.5, 1.0, 5.0, 10.0])
    
    # Compute scattering coefficients
    scattering_coeffs = np.array([
        scattering.transform(network.G, dynamics[t])
        for t in range(dynamics.shape[0])
    ])
    
    # Custom visualization
    plt.figure(figsize=(15, 10))
    
    # Plot dynamics for selected nodes
    plt.subplot(211)
    selected_nodes = [0, 5, 10, 15]  # Example nodes to track
    for node in selected_nodes:
        plt.plot(dynamics[:, node], label=f'Node {node}')
    plt.title('Signaling Dynamics of Selected Nodes')
    plt.xlabel('Time')
    plt.ylabel('Activity')
    plt.legend()
    
    # Plot scattering coefficients
    plt.subplot(212)
    for i in range(scattering_coeffs.shape[1]):
        plt.plot(scattering_coeffs[:, i], 
                label=f'{"Order 0" if i==0 else f"Scale {i}"}')
    plt.title('Geometric Scattering Coefficients')
    plt.xlabel('Time')
    plt.ylabel('Coefficient Value')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main() 