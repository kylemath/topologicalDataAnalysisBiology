import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
import scipy.signal
from matplotlib import animation

class SignalingNetwork:
    def __init__(self, n_nodes=10, p=0.3, image_shape=None, connectivity=8):
        """Initialize a signaling network.
        
        Args:
            n_nodes (int): Number of nodes (proteins) in the network
            p (float): Probability of edge formation between any two nodes
            image_shape (tuple, optional): Shape of the calcium imaging frame (height, width)
            connectivity (int, optional): 4 or 8, defining pixel neighborhood connectivity
        """
        if image_shape is not None:
            self.image_shape = image_shape
            self.n_nodes = image_shape[0] * image_shape[1]
            self.G = self._create_pixel_graph(connectivity)
        else:
            self.G = self._create_network(n_nodes, p)
            self.n_nodes = n_nodes
        
    def _create_pixel_graph(self, connectivity):
        """Create a graph where nodes are pixels and edges connect neighboring pixels."""
        G = nx.grid_2d_graph(*self.image_shape)
        
        # Add diagonal connections for 8-connectivity
        if connectivity == 8:
            height, width = self.image_shape
            for i in range(height):
                for j in range(width):
                    if i < height-1 and j < width-1:
                        G.add_edge((i,j), (i+1,j+1))  # diagonal down-right
                    if i < height-1 and j > 0:
                        G.add_edge((i,j), (i+1,j-1))  # diagonal down-left
        
        # Convert 2D coordinates to linear indices
        mapping = {(i,j): i*self.image_shape[1] + j 
                  for i,j in G.nodes()}
        G = nx.relabel_nodes(G, mapping)
        return G
        
    def _create_network(self, n_nodes, p):
        """Create a random graph as signaling network."""
        G = nx.erdos_renyi_graph(n_nodes, p)
        # Add random node features (e.g., protein expression levels)
        for node in G.nodes():
            G.nodes[node]['expression'] = np.random.normal()
        return G
    
    def visualize(self):
        """Visualize the signaling network."""
        plt.figure(figsize=(10, 10))
        pos = nx.spring_layout(self.G)
        nx.draw(self.G, pos, node_color='lightblue',
                with_labels=True, node_size=500,
                font_size=12, font_weight='bold')
        plt.title('Cell Signaling Network')
        plt.show()

class GeometricScattering:
    def __init__(self, scales=[0.1, 1.0, 10.0]):
        """Initialize geometric scattering transform.
        
        Args:
            scales (list): Scales for wavelet transform
        """
        self.scales = scales
        
    def compute_graph_laplacian(self, G):
        """Compute normalized graph Laplacian."""
        A = nx.adjacency_matrix(G)
        D = np.diag(np.sum(A.toarray(), axis=1))
        L = D - A.toarray()
        return L
    
    def geometric_wavelet_transform(self, signal, L, scale):
        """Compute geometric wavelet transform at given scale."""
        eigvals, eigvecs = np.linalg.eigh(L)
        wavelet = np.exp(-scale * eigvals)
        return eigvecs @ np.diag(wavelet) @ eigvecs.T @ signal
    
    def transform(self, G, signal):
        """Compute geometric scattering transform.
        
        Args:
            G (networkx.Graph): Input graph
            signal (np.array): Node signals
            
        Returns:
            np.array: Scattering coefficients
        """
        L = self.compute_graph_laplacian(G)
        scattering_coeffs = []
        
        # Zero-order scattering
        scattering_coeffs.append(np.mean(signal))
        
        # First-order scattering
        for scale in self.scales:
            wavelet_transform = self.geometric_wavelet_transform(signal, L, scale)
            scattering_coeffs.append(np.mean(np.abs(wavelet_transform)))
        
        return np.array(scattering_coeffs)

    def compute_distance_matrix(self, trajectories):
        """Compute pairwise distances between scattering coefficients.
        
        Args:
            trajectories (np.array): Array of shape (n_timepoints, n_features)
            
        Returns:
            np.array: Distance matrix
        """
        n_points = trajectories.shape[0]
        dist_matrix = np.zeros((n_points, n_points))
        
        for i in range(n_points):
            for j in range(i+1, n_points):
                dist = np.linalg.norm(trajectories[i] - trajectories[j])
                dist_matrix[i,j] = dist
                dist_matrix[j,i] = dist
                
        return dist_matrix

class SignalingDynamics:
    def __init__(self, network):
        """Initialize signaling dynamics simulation.
        
        Args:
            network (SignalingNetwork): Network to simulate dynamics on
        """
        self.network = network
        
    def simulate(self, n_steps=50):
        """Simulate signaling dynamics on the network.
        
        Args:
            n_steps (int): Number of time steps to simulate
            
        Returns:
            np.array: Temporal dynamics of node signals
        """
        dynamics = np.zeros((n_steps, self.network.n_nodes))
        
        # Initialize with random activation
        dynamics[0] = np.random.normal(size=self.network.n_nodes)
        
        # Simulate diffusion-like process
        A = nx.adjacency_matrix(self.network.G).toarray()
        for t in range(1, n_steps):
            # Simple dynamics: each node is influenced by its neighbors
            dynamics[t] = 0.8 * dynamics[t-1] + 0.2 * (A @ dynamics[t-1])
            # Add some noise
            dynamics[t] += 0.1 * np.random.normal(size=self.network.n_nodes)
        
        return dynamics

    def process_calcium_data(self, calcium_frames):
        """Process calcium imaging frames into network dynamics.
        
        Args:
            calcium_frames (np.array): Array of shape (n_frames, height, width)
                containing calcium imaging data
            
        Returns:
            np.array: Processed dynamics (n_frames, n_pixels)
        """
        n_frames = calcium_frames.shape[0]
        dynamics = np.zeros((n_frames, self.network.n_nodes))
        
        for t in range(n_frames):
            # Flatten each frame to match graph structure
            dynamics[t] = calcium_frames[t].flatten()
        
        return dynamics

def analyze_signaling_dynamics():
    """Example analysis of signaling dynamics using geometric scattering and GSTH."""
    # Create network
    network = SignalingNetwork(n_nodes=10, p=0.3)
    
    # Simulate dynamics
    dynamics_sim = SignalingDynamics(network)
    dynamics = dynamics_sim.simulate(n_steps=50)
    
    # Analyze using geometric scattering
    scattering = GeometricScattering(scales=[0.1, 1.0, 10.0])
    scattering_coeffs = np.array([
        scattering.transform(network.G, dynamics[t])
        for t in range(dynamics.shape[0])
    ])
    
    # Compute distance matrix for GSTH analysis
    dist_matrix = scattering.compute_distance_matrix(scattering_coeffs)
    
    # Compute persistent homology using ripser
    try:
        from ripser import ripser
        from persim import plot_diagrams
        
        # Compute persistent homology
        diagrams = ripser(dist_matrix, maxdim=1)['dgms']
        
        # Visualize results
        plt.figure(figsize=(20, 5))
        
        plt.subplot(131)
        plt.plot(dynamics)
        plt.title('Raw Signaling Dynamics')
        plt.xlabel('Time')
        plt.ylabel('Activity')
        
        plt.subplot(132)
        plt.plot(scattering_coeffs)
        plt.title('Scattering Coefficients')
        plt.xlabel('Time')
        plt.ylabel('Coefficient Value')
        plt.legend(['Order 0'] + [f'Scale {i+1}' for i in range(scattering_coeffs.shape[1]-1)])
        
        plt.subplot(133)
        plot_diagrams(diagrams, show=False)
        plt.title('Persistence Diagram')
        
        plt.tight_layout()
        plt.show()
        
    except ImportError:
        print("Please install ripser and persim packages for persistent homology analysis:")
        print("pip install ripser persim")
        
        # Show only dynamics and scattering coefficients
        plt.figure(figsize=(15, 5))
        
        plt.subplot(121)
        plt.plot(dynamics)
        plt.title('Raw Signaling Dynamics')
        plt.xlabel('Time')
        plt.ylabel('Activity')
        
        plt.subplot(122)
        plt.plot(scattering_coeffs)
        plt.title('Scattering Coefficients')
        plt.xlabel('Time')
        plt.ylabel('Coefficient Value')
        plt.legend(['Order 0'] + [f'Scale {i+1}' for i in range(scattering_coeffs.shape[1]-1)])
        
        plt.tight_layout()
        plt.show()

class CalciumSimulator:
    def __init__(self, height=32, width=32):
        """Initialize calcium dynamics simulator.
        
        Args:
            height (int): Height of the image
            width (int): Width of the image
        """
        self.height = height
        self.width = width
        self.decay_rate = 0.95  # Calcium decay rate
        self.diffusion_rate = 0.1  # Spatial diffusion rate
        self.spontaneous_rate = 0.001  # Rate of spontaneous activation
        self.activation_strength = 1.0  # Strength of activation events
        
    def simulate(self, n_frames=200):
        """Simulate calcium dynamics with diffusion and random activation.
        
        Args:
            n_frames (int): Number of frames to simulate
            
        Returns:
            np.array: Simulated calcium frames (n_frames, height, width)
        """
        frames = np.zeros((n_frames, self.height, self.width))
        current_state = np.zeros((self.height, self.width))
        
        # Create convolution kernel for diffusion
        kernel = np.array([[0.05, 0.2, 0.05],
                          [0.2, -1, 0.2],
                          [0.05, 0.2, 0.05]])
        
        for t in range(n_frames):
            # Random activation events
            random_activation = np.random.random((self.height, self.width)) < self.spontaneous_rate
            current_state += random_activation * self.activation_strength
            
            # Diffusion (using convolution)
            diffusion = scipy.signal.convolve2d(current_state, kernel, mode='same')
            current_state += self.diffusion_rate * diffusion
            
            # Decay
            current_state *= self.decay_rate
            
            # Store frame
            frames[t] = current_state
            
        return frames

def animate_calcium(frames):
    """Create animation of calcium dynamics.
    
    Args:
        frames (np.array): Calcium imaging frames (n_frames, height, width)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # First subplot: Animation
    im1 = ax1.imshow(frames[0], cmap='hot', vmin=frames.min(), vmax=frames.max())
    ax1.set_title('Calcium Dynamics')
    plt.colorbar(im1, ax=ax1)
    
    # Second subplot: Activity trace
    line, = ax2.plot([], [])
    ax2.set_xlim(0, len(frames))
    ax2.set_ylim(frames.min(), frames.max())
    ax2.set_title('Mean Activity')
    ax2.set_xlabel('Frame')
    ax2.set_ylabel('Activity')
    
    mean_activity = np.mean(frames, axis=(1,2))
    
    def update(frame):
        im1.set_array(frames[frame])
        line.set_data(range(frame+1), mean_activity[:frame+1])
        return im1, line
    
    anim = animation.FuncAnimation(fig, update, frames=len(frames),
                                 interval=50, blit=True)
    plt.tight_layout()
    return anim

def analyze_simulated_calcium():
    """Run full analysis on simulated calcium data."""
    # Import required for animation
    from matplotlib import animation
    
    # Create and simulate calcium dynamics
    simulator = CalciumSimulator(height=32, width=32)
    calcium_frames = simulator.simulate(n_frames=200)
    
    # Create animation
    anim = animate_calcium(calcium_frames)
    
    # Save animation
    try:
        anim.save('calcium_dynamics.gif', writer='pillow')
    except Exception as e:
        print(f"Could not save animation: {e}")
    
    # Run GSTH analysis
    analyze_calcium_dynamics(calcium_frames)

def analyze_calcium_dynamics(calcium_frames):
    """Analyze calcium imaging data using geometric scattering.
    
    Args:
        calcium_frames (np.array): Array of shape (n_frames, height, width)
            containing calcium imaging data
    """
    # Create network from image dimensions
    height, width = calcium_frames.shape[1:]
    network = SignalingNetwork(image_shape=(height, width))
    
    # Process calcium data
    dynamics_sim = SignalingDynamics(network)
    dynamics = dynamics_sim.process_calcium_data(calcium_frames)
    
    # Analyze using geometric scattering
    scattering = GeometricScattering(scales=[0.1, 1.0, 10.0])
    scattering_coeffs = np.array([
        scattering.transform(network.G, dynamics[t])
        for t in range(dynamics.shape[0])
    ])
    
    # Compute distance matrix for GSTH analysis
    dist_matrix = scattering.compute_distance_matrix(scattering_coeffs)
    
    # Visualize results
    try:
        from ripser import ripser
        from persim import plot_diagrams
        
        # Compute persistent homology with distance_matrix=True
        diagrams = ripser(dist_matrix, maxdim=1, distance_matrix=True)['dgms']
        
        # Visualize results
        plt.figure(figsize=(20, 10))
        
        plt.subplot(231)
        plt.imshow(calcium_frames[0], cmap='hot')
        plt.title('First Frame')
        plt.colorbar()
        
        plt.subplot(232)
        plt.imshow(np.mean(calcium_frames, axis=0), cmap='hot')
        plt.title('Mean Activity')
        plt.colorbar()
        
        plt.subplot(233)
        plt.imshow(np.std(calcium_frames, axis=0), cmap='hot')
        plt.title('Activity Variability')
        plt.colorbar()
        
        plt.subplot(234)
        plt.plot(dynamics.mean(axis=1))
        plt.title('Mean Calcium Dynamics')
        plt.xlabel('Time')
        plt.ylabel('Intensity')
        
        plt.subplot(235)
        plt.plot(scattering_coeffs)
        plt.title('Scattering Coefficients')
        plt.xlabel('Time')
        plt.ylabel('Coefficient Value')
        
        plt.subplot(236)
        plot_diagrams(diagrams, show=False)
        plt.title('Persistence Diagram')
        
        plt.tight_layout()
        plt.show()
        
    except ImportError:
        print("Please install ripser and persim packages for persistent homology analysis")
        print("pip install ripser persim")

if __name__ == "__main__":
    analyze_simulated_calcium()