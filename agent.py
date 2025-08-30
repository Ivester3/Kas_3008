import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
import torch.nn.functional as F

class DQNCNN(nn.Module):
    def __init__(self, input_shape, action_space):
        super(DQNCNN, self).__init__()
        c, h, w = input_shape  # Channels, Height, Width

        self.conv1 = nn.Conv2d(in_channels=c, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 64, kernel_size=3, padding=1)

        self.fc1 = nn.Linear(64 * h * w, 512)
        self.fc2 = nn.Linear(512, action_space)

    def forward(self, x):
        x = F.relu(self.conv1(x))  # Shape: (batch, 32, h, w)
        x = F.relu(self.conv2(x)) 
        x = F.relu(self.conv3(x))  
        x = x.view(x.size(0), -1) 
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class Agent:
    def __init__(self, input_shape, action_space, lr=1e-3):
        self.model = DQNCNN(input_shape, action_space)
        self.target_model = DQNCNN(input_shape, action_space)
        self.target_model.load_state_dict(self.model.state_dict())
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.memory = []
        self.gamma = 0.99
        self.batch_size = 64
        self.action_space = action_space
        self.update_target_steps = 1000
        self.steps_done = 0

    def act(self, state, epsilon=0.1):

        if random.random() < epsilon:
            return random.randint(0, self.action_space - 1)
        state_tensor = torch.FloatTensor(state).unsqueeze(0)  # (1, C, H, W)
        with torch.no_grad():
            return self.model(state_tensor).argmax().item()

    def remember(self, transition):
        self.memory.append(transition)
        if len(self.memory) > 10000:
            self.memory.pop(0)

    def learn(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states = zip(*batch)
        states = torch.FloatTensor(np.array(states))
        next_states = torch.FloatTensor(np.array(next_states))

        if len(states.shape) == 2:
            batch_size = states.shape[0]
            c = 4
            h = w = int(np.sqrt(states.shape[1] // c))
            states = states.view(batch_size, c, h, w)
            next_states = next_states.view(batch_size, c, h, w)

        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)

        q_values = self.model(states).gather(1, actions)
        next_q_values = self.target_model(next_states).max(1, keepdim=True)[0].detach()
        expected_q = rewards + self.gamma * next_q_values

        loss = nn.functional.mse_loss(q_values, expected_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.steps_done += 1
        if self.steps_done % self.update_target_steps == 0:
            self.target_model.load_state_dict(self.model.state_dict())
