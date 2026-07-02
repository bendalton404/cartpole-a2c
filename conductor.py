import gymnasium as gym
from agent import CartpoleAgentA2C

class Conductor:

    @staticmethod
    def train(agent: CartpoleAgentA2C, episodes: int):
        env = gym.make("CartPole-v1")
        scores = []

        for episode in range(episodes):
            score = 0
            state, _ = env.reset()
            done = False

            if episode > 0 and episode % 10 == 0:
                print(f"Last 10 avg score:  {sum(scores[-10:])/10}")
                agent.save_nets()
            
            while not done:
                action = agent.choose_action(state=state)
                next_state, reward, terminated, truncated, _ = env.step(action=action)
                done = terminated or truncated
                agent.learn(state, action, reward, next_state, done)
                score += reward
                state = next_state
        
            scores.append(score)
            agent.reset_episode()
        
        agent.save_nets()
        return scores

    @staticmethod
    def view(agent: CartpoleAgentA2C):
        env = gym.make("CartPole-v1", render_mode="human")
        agent.load_nets()
        state, _ = env.reset()
        done = False
        
        while not done:
            action = agent.choose_action(state=state)
            next_state, reward, terminated, truncated, _ = env.step(action=action)
            done = terminated or truncated
            state = next_state


if __name__ == "__main__":
    Conductor.view(CartpoleAgentA2C((4, 64, 64, 2), (4, 64, 64, 1), 1e-4, 1e-4, 0.99))