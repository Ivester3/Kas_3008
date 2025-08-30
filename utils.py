import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch 
plt.style.use('seaborn-whitegrid')
import matplotlib.colors as mcolors


def make_live_plot(title="Training Progress"):
    plt.ion() 
    fig, ax = plt.subplots(figsize=(10, 5))
    (line,) = ax.plot([], [], linewidth=2)
    ax.set_title(title, fontsize=16, pad=20)
    ax.set_xlabel("Episode", fontsize=14)
    ax.set_ylabel("Reward", fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.7)
    fig.tight_layout()
    return fig, ax, line

def update_live_plot(fig, ax, line, xs, ys):
    line.set_data(xs, ys)
    ax.relim()
    ax.autoscale_view()
    fig.canvas.draw()
    fig.canvas.flush_events()

def plot_rewards(rewards, episodes):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episodes, rewards, color='#0072B2', linewidth=2)
    ax.set_title("Training Progress", fontsize=16, pad=20)
    ax.set_xlabel("Episode", fontsize=14)
    ax.set_ylabel("Reward", fontsize=14)
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.grid(True, linestyle='--', alpha=0.7)
    fig.tight_layout()
    plt.show(block=False)
    plt.pause(0.01)
    
    
def visualize_greenhouse(env, title="Greenhouse State"):
    """Visualize greenhouse with proper layering"""
    grid = np.ones((env.grid_size, env.grid_size, 3)) 
    

    mid = env.grid_size // 2
    paths = set()
    for x in range(env.grid_size):
        paths.add((x, mid))  
        paths.add((mid, x))  
    

    if hasattr(env, 'plants'):  
        for (x, y), state in env.plants.items():
            if (x, y) not in paths:  
                if state == 0:
                    grid[x, y] = [0, 0.6, 0] 
                elif state == 1:
                    grid[x, y] = [1, 1, 0]    
                elif state == 2:
                    grid[x, y] = [1, 0, 0]    
    for (x, y) in paths:
        grid[x, y] = [1, 1, 1]
    

    if hasattr(env, 'drone_positions') and env.drone_positions:
        for i, (x, y) in enumerate(env.drone_positions):

            drone_color = [i/len(env.drone_positions), 0, 1] if len(env.drone_positions) > 1 else [0, 0, 0]
            grid[x, y] = drone_color
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(grid, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=16, pad=15)
    legend_elements = [
        Patch(color=[0, 0.6, 0], label='Healthy'),
        Patch(color=[1, 1, 0], label='Thirsty'),
        Patch(color=[1, 0, 0], label='Dead'),
        Patch(color=[1, 1, 1], label='Path'),
        Patch(color=[0, 0, 0], label='Drone'),
    ]
    ax.legend(
        handles=legend_elements,
        bbox_to_anchor=(1.05, 1),
        loc='upper right',
        fontsize=12,
        frameon=True
    ).get_frame().set_edgecolor('gray')
    
    fig.tight_layout(rect=[0, 0, 0.88, 1])
    plt.show(block=False)

def visualize_snapshots(snapshots, grid_size, titles=None):
    """Visualize multiple greenhouse state snapshots with proper plant colors"""
    n = len(snapshots)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols*6, rows*6))
    
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    # Color definitions
    healthy = [0, 0.6, 0]  # Green
    thirsty = [1, 1, 0]    # Yellow
    dead = [1, 0, 0]       # Red
    path = [1, 1, 1]       # White
    drone_color = [0, 0, 0] # Black
    
    for idx, ax in enumerate(axes):
        if idx < n:
            # Create RGB grid from snapshot data
            grid = np.ones((grid_size, grid_size, 3)) * path  # Start with white paths
            
            # Add plants (assuming snapshots contain plant states)
            for x in range(grid_size):
                for y in range(grid_size):
                    if (x, y) in snapshots[idx]['plants']:
                        state = snapshots[idx]['plants'][(x,y)]
                        if state == 0:
                            grid[x,y] = healthy
                        elif state == 1:
                            grid[x,y] = thirsty
                        elif state == 2:
                            grid[x,y] = dead
            
            # Add drones (assuming snapshots contain drone positions)
            for (x,y) in snapshots[idx]['drones']:
                grid[x,y] = drone_color
            
            ax.imshow(grid, interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            title = titles[idx] if titles else f"Step {idx}"
            ax.set_title(title, fontsize=16, pad=10)
            
            if idx == 0:
                legend_elements = [
                    Patch(color=healthy, label='Healthy'),
                    Patch(color=thirsty, label='Thirsty'),
                    Patch(color=dead, label='Dead'),
                    Patch(color=path, label='Path'),
                    Patch(color=drone_color, label='Drone'),
                ]
                ax.legend(
                    handles=legend_elements,
                    bbox_to_anchor=(1.05, 1),
                    loc='upper right',
                    fontsize=12,
                    frameon=True
                )
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.show(block=False)
    
# def visualize_snapshots(snapshots, grid_size, titles=None):
    """Visualize pre-rendered greenhouse snapshots"""
    n = len(snapshots)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols*6, rows*6))
    
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    # Define expected colors
    expected_colors = {
        'healthy': np.array([0, 0.6, 0]),
        'thirsty': np.array([1, 1, 0]),
        'dead': np.array([1, 0, 0]),
        'path': np.array([1, 1, 1]),
        'drone': np.array([0, 0, 0])
    }
    
    for idx, ax in enumerate(axes):
        if idx < n:
            # Directly display the pre-rendered grid
            ax.imshow(snapshots[idx], interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            title = titles[idx] if titles else f"Step {idx}"
            ax.set_title(title, fontsize=16, pad=10)
            
            if idx == 0:
                legend_elements = [
                    Patch(color=expected_colors['healthy'], label='Healthy'),
                    Patch(color=expected_colors['thirsty'], label='Thirsty'),
                    Patch(color=expected_colors['dead'], label='Dead'),
                    Patch(color=expected_colors['path'], label='Path'),
                    Patch(color=expected_colors['drone'], label='Drone'),
                ]
                ax.legend(
                    handles=legend_elements,
                    bbox_to_anchor=(1.05, 1),
                    loc='upper right',
                    fontsize=12,
                    frameon=True
                )
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.show(block=False)
    
def visualize_snapshots(snapshots, grid_size, titles=None):
    """Visualize pre-rendered greenhouse snapshots while preserving paths"""
    n = len(snapshots)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols*6, rows*6))
    
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    # Define expected colors
    expected_colors = {
        'healthy': np.array([0, 0.6, 0]),
        'thirsty': np.array([1, 1, 0]),
        'dead': np.array([1, 0, 0]),
        'path': np.array([1, 1, 1]),  # White paths
        'drone': np.array([0, 0, 0])
    }
    
    for idx, ax in enumerate(axes):
        if idx < n:
            # Make a copy of the snapshot to modify
            display_grid = np.copy(snapshots[idx])
            
            # ENFORCE CENTRAL CROSS PATHS
            mid = grid_size // 2
            display_grid[mid, :] = expected_colors['path']  # Horizontal path
            display_grid[:, mid] = expected_colors['path']  # Vertical path
            
            # Show the modified grid
            ax.imshow(display_grid, interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            title = titles[idx] if titles else f"Step {idx}"
            ax.set_title(title, fontsize=16, pad=10)
            
            if idx == 0:
                legend_elements = [
                    Patch(color=expected_colors['healthy'], label='Healthy'),
                    Patch(color=expected_colors['thirsty'], label='Thirsty'),
                    Patch(color=expected_colors['dead'], label='Dead'),
                    Patch(color=expected_colors['path'], label='Path'),
                    Patch(color=expected_colors['drone'], label='Drone'),
                ]
                ax.legend(
                    handles=legend_elements,
                    bbox_to_anchor=(1.05, 1),
                    loc='upper right',
                    fontsize=12,
                    frameon=True
                )
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.show(block=False)
    
def plot_drone_heatmap(heatmap, title="Drone Movement Heatmap"):
    plt.figure(figsize=(6, 6))
    plt.imshow(heatmap, cmap='hot', interpolation='nearest')
    plt.title(title)
    plt.colorbar(label="Visits")
    plt.xlabel("Y")
    plt.ylabel("X")
    plt.show(block=False)

def plot_multi_heatmaps(data_dict, figsize=(16, 5), cmap='hot'):
    """
    Plot multiple heatmaps side by side.

    Args:
        data_dict (dict): Keys are subplot titles, values are 2D numpy arrays.
        figsize (tuple): Figure size.
        cmap (str): Colormap to use.
    """
    num_maps = len(data_dict)
    fig, axes = plt.subplots(1, num_maps, figsize=figsize)
    
    if num_maps == 1:
        axes = [axes] 
    
    for ax, (title, heatmap) in zip(axes, data_dict.items()):
        im = ax.imshow(heatmap, cmap=cmap, interpolation='nearest')
        ax.set_title(title)
        ax.set_xlabel("Y")
        ax.set_ylabel("X")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show(block=False)
    

def plot_training_metrics(episodes, alive_list, dead_list, thirsty_list, watered_ratio_list, epsilon_list):
    plt.figure(figsize=(14, 6))


    plt.subplot(1, 2, 1)
    plt.plot(episodes, alive_list, label='Alive Plants', color='green')
    plt.plot(episodes, dead_list, label='Dead Plants', color='red')
    plt.plot(episodes, thirsty_list, label='Thirsty Plants', color='yellow')
    plt.xlabel('Episode')
    plt.ylabel('Count')
    plt.title('Alive vs Dead vs Thirsty Plants')
    plt.legend()
    plt.grid(True)


    plt.subplot(1, 2, 2)
    plt.plot(episodes, watered_ratio_list, label='Watered Ratio', color='blue')
    plt.plot(episodes, epsilon_list, label='Epsilon', color='orange')
    plt.xlabel('Episode')
    plt.ylabel('Ratio / Epsilon')
    plt.title('Watered Ratio & Epsilon Over Time')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show(block=False)
