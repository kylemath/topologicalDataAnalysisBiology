import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.spatial.distance import pdist, squareform

class CellCollective:
    def __init__(self, n_cells_type1=20, n_cells_type2=20, n_cells_type3=20, box_size=10.0):
        """Initialize collective cell system with three cell types.
        
        Args:
            n_cells_type1 (int): Number of type 1 cells (blue)
            n_cells_type2 (int): Number of type 2 cells (red)
            n_cells_type3 (int): Number of type 3 cells (green)
            box_size (float): Size of 2D simulation box
        """
        self.n_cells_type1 = n_cells_type1
        self.n_cells_type2 = n_cells_type2
        self.n_cells_type3 = n_cells_type3
        self.n_cells = n_cells_type1 + n_cells_type2 + n_cells_type3
        self.box_size = box_size
        
        # Cell positions and velocities
        # Add padding of cell_radius to keep cells fully within visible bounds
        self.cell_radius = 0.3
        padding = self.cell_radius
        self.positions = np.random.uniform(padding, box_size-padding, size=(self.n_cells, 2))
        self.velocities = np.zeros((self.n_cells, 2))
        self.cell_types = np.array([0]*n_cells_type1 + [1]*n_cells_type2 + [2]*n_cells_type3)
        
        # Parameters for type 1 cells (blue)
        self.params_type1 = {
            'adhesion_strength': 1.5,    # Strong self-adhesion
            'polarity_strength': 0.9,    # Moderate polarity
            'preferred_distance': 1.2,    # Preferred spacing
        }
        
        # Parameters for type 2 cells (red)
        self.params_type2 = {
            'adhesion_strength': 1.5,    # Moderate self-adhesion
            'polarity_strength': 0.9,    # Stronger polarity
            'preferred_distance': 2.4,    # Larger spacing
        }
        
        # Parameters for type 3 cells (green)
        self.params_type3 = {
            'adhesion_strength': 1.5,    # Weak self-adhesion
            'polarity_strength': 1.8,    # Strong polarity
            'preferred_distance': 1.1,    # Medium spacing
        }
        
        # Cross-type interaction parameters (matrix form)
        self.cross_params = {
            (0,1): {'adhesion_strength': 0.1, 'polarity_strength': 0.6, 'preferred_distance': 3.6},
            (0,2): {'adhesion_strength': 0.5, 'polarity_strength': 0.4, 'preferred_distance': 2.9},
            (1,2): {'adhesion_strength': 0.3, 'polarity_strength': 0.5, 'preferred_distance': 1.4},
        }
        
        # Shared parameters
        self.adhesion_range = 1.2
        self.noise_strength = 1.8
        self.dt = 0.05
        
        # Cell polarities
        self.polarities = np.random.uniform(0, 2*np.pi, size=self.n_cells)

    def get_interaction_params(self, type1, type2):
        """Get interaction parameters between two cell types."""
        if type1 == type2:
            if type1 == 0:
                return self.params_type1
            elif type1 == 1:
                return self.params_type2
            else:
                return self.params_type3
        else:
            key = tuple(sorted([type1, type2]))
            return self.cross_params[key]

    def compute_adhesion_forces(self):
        """Compute adhesion forces between cells with type-specific interactions."""
        forces = np.zeros_like(self.positions)
        
        for i in range(self.n_cells):
            for j in range(i+1, self.n_cells):
                dx = self.positions[j,0] - self.positions[i,0]
                dy = self.positions[j,1] - self.positions[i,1]
                r = np.sqrt(dx**2 + dy**2)
                
                if r < self.adhesion_range * 1.5:
                    direction = np.array([dx, dy]) / r
                    
                    # Get interaction parameters based on cell types
                    params = self.get_interaction_params(self.cell_types[i], self.cell_types[j])
                    adhesion_str = params['adhesion_strength']
                    pref_dist = params['preferred_distance']
                    
                    # Strong repulsion at close distances
                    repulsion = 5.0 * np.exp(-r) * (r < 1.0)
                    
                    # Type-specific adhesion
                    deviation = r - pref_dist
                    adhesion = adhesion_str * deviation * (
                        1.0 / (1.0 + np.abs(deviation))
                    )
                    
                    force = direction * (adhesion - repulsion)
                    forces[i] += force
                    forces[j] -= force
        
        return forces

    def update_polarities(self):
        """Update cell polarity angles with some random rotation."""
        self.polarities += np.random.normal(0, 0.1, size=self.n_cells)
        
    def step(self):
        """Perform one simulation step with type-specific behaviors."""
        self.update_polarities()
        
        # Compute type-specific polar forces
        polar_forces = np.zeros_like(self.positions)
        for i in range(self.n_cells):
            polarity_str = (self.params_type1['polarity_strength'] 
                          if self.cell_types[i] == 0 
                          else self.params_type2['polarity_strength'] 
                          if self.cell_types[i] == 1 
                          else self.params_type3['polarity_strength'])
            polar_forces[i] = np.array([np.cos(self.polarities[i]),
                                      np.sin(self.polarities[i])]) * polarity_str
        
        adhesion_forces = self.compute_adhesion_forces()
        noise = np.random.normal(0, self.noise_strength, size=(self.n_cells, 2))
        
        self.velocities = (polar_forces + adhesion_forces + noise)
        new_positions = self.positions + self.velocities * self.dt
        
        # Improved boundary handling with padding
        padding = self.cell_radius
        for i in range(self.n_cells):
            for dim in [0, 1]:
                if new_positions[i,dim] < padding:
                    new_positions[i,dim] = padding
                    self.velocities[i,dim] *= -0.5  # Reduce velocity on bounce
                elif new_positions[i,dim] > self.box_size - padding:
                    new_positions[i,dim] = self.box_size - padding
                    self.velocities[i,dim] *= -0.5  # Reduce velocity on bounce
        
        self.positions = new_positions

    def visualize_step(self, ax):
        """Visualize current state with different colors for each cell type."""
        ax.clear()
        
        # Plot cells with type-specific colors and increased size
        colors = ['lightblue' if t == 0 else 'pink' if t == 1 else 'lightgreen' for t in self.cell_types]
        edges = ['blue' if t == 0 else 'red' if t == 1 else 'green' for t in self.cell_types]
        
        # Increase marker size for better visibility
        cell_size = 100  # Increased from 100
        scatter = ax.scatter(self.positions[:,0], self.positions[:,1], 
                           s=cell_size, c=colors, edgecolor=edges)
        
        artists = [scatter]
        
        # Plot connections between nearby cells
        for i in range(self.n_cells):
            for j in range(i+1, self.n_cells):
                dx = self.positions[j,0] - self.positions[i,0]
                dy = self.positions[j,1] - self.positions[i,1]
                r = np.sqrt(dx**2 + dy**2)
                
                if r < 1.5:
                    x1, y1 = self.positions[i]
                    x2, y2 = self.positions[j]
                    
                    # Color based on cell types
                    if self.cell_types[i] == self.cell_types[j]:
                        if self.cell_types[i] == 0:
                            color = [0, 0.7, 1, 0.6]  # Blue for type 1
                        elif self.cell_types[i] == 1:
                            color = [1, 0.7, 0.7, 0.6]  # Pink for type 2
                        else:
                            color = [0.7, 1, 0.7, 0.6]  # Green for type 3
                    else:
                        color = [0.7, 0.7, 0.7, 0.4]  # Gray for cross-type
                    
                    line = ax.plot([x1, x2], [y1, y2],
                                 color=color, linewidth=2)[0]
                    artists.append(line)
        
        # Plot polarity vectors with increased size
        quiver = ax.quiver(self.positions[:,0], self.positions[:,1],
                          np.cos(self.polarities), np.sin(self.polarities),
                          scale=30, color=edges, width=0.005)  # Adjusted scale and width
        artists.append(quiver)
        
        # Add padding to the plot limits
        padding = self.cell_radius * 2
        ax.set_xlim(-padding, self.box_size + padding)
        ax.set_ylim(-padding, self.box_size + padding)
        ax.set_aspect('equal')
        ax.set_title(f'Cell Collective Motion (t={self.dt})')
        
        return artists

def animate_collective():
    """Create animation of collective cell motion."""
    # Reduced number of cells and increased box size for better visibility
    collective = CellCollective(n_cells_type1=180, n_cells_type2=180, n_cells_type3=180, box_size=18.0)
    
    fig, ax = plt.subplots(figsize=(10, 10))  # Increased figure size
    
    def update(frame):
        collective.step()
        return collective.visualize_step(ax)
    
    anim = FuncAnimation(fig, update, frames=200, interval=50, blit=True)
    plt.show()


if __name__ == "__main__":
    # Run animation
    animate_collective()
    
   