import torch, os
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, layer_neurons: tuple[int]):
        super().__init__()
        self.fcs = nn.ModuleList()
        for idx in range(len(layer_neurons)-1):
            inputs, outputs = layer_neurons[idx], layer_neurons[idx+1]
            layer = nn.Linear(in_features=inputs, out_features=outputs)
            self.fcs.append(layer)
    
    def forward(self, x):
        for layer in self.fcs[:-1]:
            x = torch.relu(layer.forward(x))
        return self.fcs[-1].forward(x)


class CartpoleAgentA2C:
    def __init__(self, policy_net_shape, value_net_shape, alpha_theta, alpha_w, gamma):
        # the policy_net is an approximator for the policy function pi, with parameters theta
        # the value_net is an approximator for the state-value function v-hat, with parameters w

        self.policy_net = MLP(layer_neurons=policy_net_shape)
        self.value_net = MLP(layer_neurons=value_net_shape)
        self.policy_optim = torch.optim.Adam(params=self.policy_net.parameters(), lr=alpha_theta)
        self.value_optim = torch.optim.Adam(params=self.value_net.parameters(), lr=alpha_w)
        self.gamma = gamma

        self.I = 1
        self.action_dist = None


    def reset_episode(self):
        self.I = 1
        self.action_dist = None


    def save_nets(self):
        torch.save(self.policy_net.state_dict(), 'net_params/policy_net.pth')
        torch.save(self.value_net.state_dict(), 'net_params/value_net.pth')

    
    def load_nets(self):
        base = os.path.dirname(os.path.abspath(__file__))
        policy_path = os.path.join(base, 'net_params', 'policy_net.pth')
        value_path = os.path.join(base, 'net_params', 'value_net.pth')
        self.policy_net.load_state_dict(torch.load(policy_path))
        self.value_net.load_state_dict(torch.load(value_path))


    def choose_action(self, state):
        state = torch.tensor(data=state, dtype=torch.float32)
        logits = self.policy_net.forward(state)
        
        # calculates softmax internally
        self.action_dist = torch.distributions.Categorical(logits=logits)
        return self.action_dist.sample().item()
    

    def learn(self, state, action, reward, next_state, done):
        state = torch.tensor(data=state, dtype=torch.float32)
        action = torch.tensor(data=action)
        reward = torch.tensor(data=reward)
        next_state = torch.tensor(data=next_state, dtype=torch.float32)
        done = torch.tensor(data=done, dtype=torch.int32)

        value = self.value_net.forward(state)
        next_value = self.value_net.forward(next_state).detach()
        target = reward + self.gamma * (1 - done) * next_value
        delta = target - value
        
        # sutton and barto updates to parameters are the following:
        # theta += alpha_theta * I * delta * gradient(ln(action prob))
        # w += alpha_w * delta * gradient(value)
        
        # the update rules are for gradient ascent on the objective function J (estimate of discounted total reward)
        # policy gradient theorem says that gradient(J) = Expectation(Q(s,a) * gradient(ln(action prob)))
        # Q(s,a) = reward + gamma * next_value
        # can use the advantage function A = Q(s,a) - V(s) (which is the td error, delta) to reduce variance
        # the policy gradient theorem still works with the advantage rather than Q(s,a)

        # torch works on gradient descent rather than ascent
        # loss = -1 * delta
        # so the loss must be scaled in the same manner as the update rules

        policy_loss = -self.I * delta.detach() * self.action_dist.log_prob(action)
        self.policy_net.zero_grad()
        policy_loss.backward()
        self.policy_optim.step()
        value_loss = self.I * delta.pow(2)
        self.value_net.zero_grad()
        value_loss.backward()
        self.value_optim.step()

        self.I *= self.gamma

