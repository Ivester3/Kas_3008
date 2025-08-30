import numpy as np
from environment import GreenhouseEnv
from agent import Agent
from utils import plot_rewards, visualize_greenhouse, visualize_snapshots, plot_multi_heatmaps, plot_drone_heatmap, plot_training_metrics
from utils import make_live_plot, update_live_plot

def train():
    env = GreenhouseEnv(grid_size=8, max_steps=200 )
    input_shape = (5 + env.num_drones, env.grid_size, env.grid_size)
    action_space = 5
    agents = [Agent(input_shape, action_space), Agent(input_shape, action_space)]
    env.autopilot_mode = True 
    num_episodes = 1501
    epsilon = 1.0
    decay_factor = 0.995
    rewards_history = []
    rewards_history_100, episodes_list_100 = [], []
    fig100, ax100, line100 = make_live_plot("First 100 Episodes (live)")

    drone_heatmap = np.zeros((env.grid_size, env.grid_size))
    watered_heatmap = np.zeros((env.grid_size, env.grid_size))
    thirsty_heatmap = np.zeros((env.grid_size, env.grid_size))
    snapshots, snapshot_titles = [], []


    episodes_list, alive_list, dead_list, watered_ratio_list, epsilon_list, thirsty_list = [], [], [], [], [], []


    micro_steps_per_step = 100  

    for episode in range(num_episodes):
        state = env.reset(num_drones=len(agents))
        total_rewards = [0 for _ in agents]
        step_count = 0
        plants_watered_total = 0
        done = False

        while not done and step_count < env.max_steps:
            day_rewards = [0 for _ in agents]

            for _ in range(micro_steps_per_step):
                actions = [agent.act(state, epsilon) for agent in agents]
                next_state, rewards, done, info = env.step(actions)

                for i, agent in enumerate(agents):
                    agent.remember((state, actions[i], rewards[i], next_state))
                    day_rewards[i] += rewards[i]

                for x, y in env.drone_positions:
                    drone_heatmap[x, y] += 1
                for x, y in info.get("watered_positions", []):
                    watered_heatmap[x, y] += 1
                for x, y in info.get("thirsty_positions", []):
                    thirsty_heatmap[x, y] += 1

                plants_watered_total += info.get("plants_watered", 0)
                state = next_state

                if done:
                    break


            for agent in agents:
                agent.learn()


            for i in range(len(agents)):
                total_rewards[i] += day_rewards[i]

            step_count += 1
            epsilon = max(0.011, epsilon * decay_factor)
        
        rewards_history_100.append(sum(total_rewards))
        episodes_list_100.append(episode)
        
        if episode < 100:
            rewards_history_100.append(sum(total_rewards))
            episodes_list_100.append(episode)
            update_live_plot(fig100, ax100, line100, episodes_list_100, rewards_history_100)
            
        if episode % 50 == 0:
            n_alive = sum(1 for v in env.plants.values() if v == 0)
            n_thirsty = sum(1 for v in env.plants.values() if v == 1)
            n_dead = sum(1 for v in env.plants.values() if v == 2)
            total_thirst_events = info.get("total_thirst_events", 0)

            rewards_history.append(sum(total_rewards))
            episodes_list.append(episode)
            alive_list.append(n_alive)
            dead_list.append(n_dead)
            thirsty_list.append(n_thirsty)
            watered_ratio_list.append(plants_watered_total / max(total_thirst_events, 1))
            epsilon_list.append(epsilon)

            print(f"Episode {episode}, Rewards: [{total_rewards[-1]:.2f}, {total_rewards[-2]:.2f}], "
                  f"Epsilon: {epsilon:.3f}, Alive: {n_alive}, Thirsty: {n_thirsty}, Dead: {n_dead}, "
                  f"Thirst events: {total_thirst_events}, Watered: {plants_watered_total}")

            grid = np.ones((env.grid_size, env.grid_size, 3))
            for x in range(env.grid_size):
                for y in range(env.grid_size):
                    state_val = env.plants.get((x, y), -1)
                    if state_val == 0: grid[x, y] = [0, 0.6, 0]
                    elif state_val == 1: grid[x, y] = [1, 1, 0]
                    elif state_val == 2: grid[x, y] = [1, 0, 0]
                    else: grid[x, y] = [1, 1, 1]

            for x, y in env.drone_positions:
                grid[x, y] = [0, 0, 0]

            snapshots.append(grid)
            snapshot_titles.append(f"Episode {episode}")


    plot_rewards(rewards_history, episodes_list)
    plot_drone_heatmap(drone_heatmap)
    plot_multi_heatmaps({
        "Watered Plants": watered_heatmap,
        "Thirsty Plants": thirsty_heatmap,
    }, cmap='YlGnBu')
    plot_training_metrics(episodes_list, alive_list, dead_list, thirsty_list, watered_ratio_list, epsilon_list)

    input("Press Enter to exit and close all plots...")

if __name__ == "__main__":
    train()
