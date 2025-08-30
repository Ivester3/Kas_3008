from turtle import done
import numpy as np
import random

class GreenhouseEnv:
    def __init__(self, grid_size=8, max_steps=200):
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.num_drones = 4
        self.autopilot_mode = False
        self.reset()

    def reset(self, num_drones=2, max_thirst_steps=25):
        self.num_drones = num_drones
        self.steps_count = 0
        self.max_thirst_steps = max_thirst_steps
        self.thirst_steps = {}
        self.plants = {}
        self.total_thirst_events = 0

        all_positions = [(x, y) for x in range(self.grid_size) for y in range(self.grid_size)]
        self.drone_positions = random.sample(all_positions, self.num_drones)


        for x in range(self.grid_size):
            for y in range(self.grid_size):
                self.plants[(x, y)] = 0  

        return self.get_state()

    def get_state(self):
        state = np.zeros((5 + self.num_drones, self.grid_size, self.grid_size), dtype=np.float32)

        for (x, y), status in self.plants.items():
            state[status, x, y] = 1.0

        for (x, y), count in self.thirst_steps.items():
            norm = min(count / self.max_thirst_steps, 1.0)
            state[3, x, y] = norm

        for i, (x, y) in enumerate(self.drone_positions):
            state[4 + i, x, y] = 1.0

        return state
    
    
    def move_drones(self, actions):
        rewards = [0 for _ in range(self.num_drones)]
        new_positions = []
        watered_positions = []

        thirsty_positions = [pos for pos, state in self.plants.items() if state == 1]
        thirsty_with_time = [(pos, self.thirst_steps.get(pos, 0)) for pos in thirsty_positions]
        thirsty_with_time.sort(key=lambda x: x[1], reverse=True)

        prev_distances = []
        for x, y in self.drone_positions:
            if thirsty_positions:
                prev_distances.append(min(abs(x - tx) + abs(y - ty) for tx, ty in thirsty_positions))
            else:
                prev_distances.append(0)

        for i, (x, y) in enumerate(self.drone_positions):
            action = actions[i]
            new_x, new_y = x, y

            if action == 0 and x > 0: new_x -= 1
            elif action == 1 and x < self.grid_size - 1: new_x += 1
            elif action == 2 and y > 0: new_y -= 1
            elif action == 3 and y < self.grid_size - 1: new_y += 1

            new_positions.append((new_x, new_y))
            if action in [0, 1, 2, 3]:
                rewards[i] -= 0.1 

        self.drone_positions = new_positions


        for i, (x, y) in enumerate(self.drone_positions):
            if thirsty_positions:
                new_distance = min(abs(x - tx) + abs(y - ty) for tx, ty in thirsty_positions)
                if new_distance < prev_distances[i]:
                    rewards[i] += 0.5  

        plants_watered = 0

        for i, (x, y) in enumerate(self.drone_positions):
            if actions[i] == 4: 
                if self.autopilot_mode and thirsty_with_time:
                    target_pos = thirsty_with_time[0][0]
                    if (x, y) != target_pos:
                        self.drone_positions[i] = target_pos
                        x, y = target_pos

                if (x, y) in self.plants:
                    state = self.plants[(x, y)]
                    if state == 1:  
                        self.plants[(x, y)] = 0
                        self.thirst_steps[(x, y)] = 0
                        plants_watered += 1
                        watered_positions.append((x, y))
                        rewards[i] += 10  
                    elif state == 0:  
                        rewards[i] -= 1
                    elif state == 2:  
                        rewards[i] -= 2
                else:
                    rewards[i] -= 5 

        thirsty_plants = [p for p, s in self.plants.items() if s == 1]
        healthy_plants = [p for p, s in self.plants.items() if s == 0]
        dead_plants = [p for p, s in self.plants.items() if s == 2]

        global_reward = (
            +5 * len(healthy_plants)   
            -30 * len(dead_plants)     
        ) / self.num_drones

        global_reward += (
            -0.15 * len(thirsty_plants) / self.num_drones   
            +0.3 * len(healthy_plants) / self.num_drones   
        )


        for i in range(self.num_drones):
            rewards[i] += global_reward
    
        info = {
            "plants_watered": plants_watered,
            "watered_positions": watered_positions,
            "alive": len(healthy_plants),
            "thirsty": len(thirsty_plants),
            "dead": len(dead_plants),
            "thirst_events": self.total_thirst_events
        }

        return self.get_state(), rewards, info


    def update_thirst(self):
        dead_penalty = 0
        thirsty_positions = []

        if not hasattr(self, "thirst_count"):
            self.thirst_count = {pos: 0 for pos in self.plants}

        thirsty_now = sum(1 for s in self.plants.values() if s == 1)
        max_thirsty_allowed = self.num_drones * (self.max_thirst_steps // 5)
        max_thirst_events_total = 150 


        if self.total_thirst_events >= max_thirst_events_total:
            thirst_prob = 0
        elif thirsty_now >= max_thirsty_allowed:
            thirst_prob = 0.05
        else:
            ratio = thirsty_now / max_thirsty_allowed
            thirst_prob = 0.2 * (1 - 0.5 * ratio)
        for pos, state in self.plants.items():
            if state == 1:
                self.thirst_steps[pos] = self.thirst_steps.get(pos, 0) + 1
                if self.thirst_steps[pos] >= self.max_thirst_steps:
                    self.plants[pos] = 2
        if thirst_prob > 0:
            all_healthy = [pos for pos, st in self.plants.items() if st == 0]
            if all_healthy:
                weights = [1 / (1 + self.thirst_count[pos]) for pos in all_healthy]
                num_new = np.random.binomial(len(all_healthy), thirst_prob / 2)
                num_new = min(num_new, len(all_healthy))

                if num_new > 0:
                    chosen = random.choices(all_healthy, weights=weights, k=num_new)
                    for pos in chosen:
                        self.plants[pos] = 1
                        self.thirst_steps[pos] = 0
                        self.total_thirst_events += 1
                        self.thirst_count[pos] += 1
                        thirsty_positions.append(pos)

        return thirsty_positions, dead_penalty


    def step(self, actions):
        self.steps_count += 1
        next_state, rewards, info = self.move_drones(actions)
        thirsty_positions, dead_penalty = self.update_thirst()
        done = self.steps_count >= self.max_steps

        for i in range(self.num_drones):
            rewards[i] -= dead_penalty
        info["thirsty_positions"] = thirsty_positions
        info["total_thirst_events"] = self.total_thirst_events
        return next_state, rewards, done, info


