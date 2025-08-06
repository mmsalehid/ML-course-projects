import random
import time
import matplotlib.pyplot as plt

# class Location:
#     def __init__(self, x, y, obj=None):
#         self.x = x
#         self.y = y
#         self.obj = obj
    
#     def __eq__(self, other):
#         return self.x == other.x and self.y == other.y
    
#     def __hash__(self):
#         return hash((self.x, self.y))


class State:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def get_actions(self, world):
        moves = []
        x = self.x
        y = self.y
        if x > 0 and world.get_obj(x - 1, y) != 'O':
            moves.append(State(x - 1, y))
        else:
            moves.append(State(x, y))
        if x < world.width - 1 and world.get_obj(x + 1, y) != 'O':
            moves.append(State(x + 1, y))
        else:
            moves.append(State(x, y))
        if y > 0 and world.get_obj(x, y - 1) != 'O':
            moves.append(State(x, y - 1))
        else:
            moves.append(State(x, y))
        if y < world.height - 1 and world.get_obj(x, y + 1) != 'O':
            moves.append(State(x, y + 1))
        else:
            moves.append(State(x, y))
        return moves
    


    def __eq__(self, other):
        return self.x == other.x and self.y == other.y


    def __hash__(self):
        return hash((self.x, self.y))

    def __str__(self):
        return f'State at ({self.x}, {self.y})'
    

class Agent:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def get_location(self):
        return self.x, self.y

    def set_location(self, location):
        self.location = location

    # def get_obj(self):
    #     return self.obj

    # def set_obj(self, obj):
    #     self.location.obj = obj

    def __str__(self):
        return f'Agent at ({self.x}, {self.y})'
    
class World:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.grid = [[' ' for x in range(width)] for y in range(height)]
        
    def get_location(self, x, y):
        return self.grid[y][x]
    
    def get_obj(self, x, y):
        return self.grid[y][x]
    
    def set_obj(self, x, y, obj):
        self.grid[y][x] = obj
    
    def goal_test(self, x, y):
        return self.grid[y][x] == 'G'
    

    def __str__(self):
        return f'World of size {self.width}x{self.height}'

# State: location of the agent

# class QueueVal():

#     def __init__(self, state, action):
#         self.state = state
#         self.action = action

#     def update_queue_value(self, value):
#         self.queue_value = value
    

#initialize a 10 by 10 world
n=10
world = World(n, n)
#initialize the agent at location (0, 0)
agent = Agent(0,0)
#set the goal at location (9, 9)
world.set_obj(n-1, n-1, 'G')

#initialize some obstacles
# for 10 by 10 world
# world.set_obj(2,2, 'O')
# world.set_obj(3, 2, 'O')
# world.set_obj(2, 3, 'O')



world.set_obj(1, 0, 'O')
world.set_obj(1, 1, 'O')
world.set_obj(1, 3, 'O')
world.set_obj(1, 4, 'O')
world.set_obj(0, 4, 'O')
world.set_obj(2, 5, 'O')
world.set_obj(4, 5, 'O')
world.set_obj(4, 7, 'O')
world.set_obj(4, 8, 'O')
world.set_obj(5, 2, 'O')
world.set_obj(5, 5, 'O')
world.set_obj(6, 2, 'O')
world.set_obj(6, 3, 'O')
world.set_obj(6, 4, 'O')
world.set_obj(6, 5, 'O')
world.set_obj(6, 8, 'O')
world.set_obj(6, 9, 'O')
world.set_obj(7, 6, 'O')
world.set_obj(8, 7, 'O')
world.set_obj(8, 8, 'O')
# world.set_obj(8, 4, 'O')

#for 5 by 5 world

# world.set_obj(1,1, 'O')
# world.set_obj(1, 2, 'O')
# world.set_obj(2, 1, 'O')

#draw the world
def draw_world(world, agent):
    for y in range(world.height):
        for x in range(world.width):
            if world.get_obj(x, y) == 'G':
                print('G', end=' ')
            elif world.get_obj(x, y) == 'O':
                print('O', end=' ')
            elif agent.get_location() == world.get_location(x, y):
                print('A', end=' ')
            else:
                print('.', end=' ')
        print()

def draw_path(world, agent, path):
    for y in range(world.height):
        for x in range(world.width):
            if world.get_obj(x, y) == 'G':
                print('G', end=' ')
            elif world.get_obj(x, y) == 'O':
                print('O', end=' ')
            # elif agent.get_location() == world.get_location(x, y):
            #     print('A', end=' ')
            elif State(x,y) in path:
                print('x', end=' ')
            else:
                print('.', end=' ')
        print()

#Sarsa algorithm
random.seed(time.time())


def find_optimal_policy_from_queue(q):
    optimal_policy = {}
    for y in range(world.height):
        for x in range(world.width):
            if world.get_obj(x, y) != 'O':
                actions = State(x, y).get_actions(world)
                optimal_policy[State(x, y)] = max(range(4), key=lambda a: q[(State(x, y), a)])
    return optimal_policy

def sarsa(world, agent, alpha=0.1, gamma=0.9, epsilon=0.1, episodes=1000, R=-1):
    q = {}
    actions = range(4)
    for y in range(world.height):
        for x in range(world.width):
            for action in range(4):
                q[(State(x,y), action)] = 0
    action = random.choice(actions)
    rewards = []
    for _ in range(episodes):
        sum_of_rewards = 0
        state = State(agent.x, agent.y)
        path = [state]
        while not world.goal_test(state.x, state.y):
            next_state = state.get_actions(world)[action]
            if random.random() < epsilon:
                next_action = random.choice(actions)
            else:
                next_action = max(actions, key=lambda a: q[(next_state, a)])
            q[(state, action)] += alpha * (-1 + gamma * q[(next_state, next_action)] - q[(state, action)])
            sum_of_rewards += R
            state = next_state
            action = next_action
            path.append(state)
        rewards.append(sum_of_rewards)
        # print(sum_of_rewards)
        # draw_path(world, agent, path)
        # print('-----------------')
    return rewards, find_optimal_policy_from_queue(q)

def queue(world, agent, alpha=0.1, gamma=0.9, epsilon=0.1, episodes=1000, R=-1):
    q = {}
    actions = range(4)
    for y in range(world.height):
        for x in range(world.width):
            for action in range(4):
                q[(State(x,y), action)] = 0
    action = random.choice(actions)
    rewards = []
    for _ in range(episodes):
        sum_of_rewards = 0
        state = State(agent.x, agent.y)
        path = [state]
        while not world.goal_test(state.x, state.y):
            next_state = state.get_actions(world)[action]
            best_next_action = max(actions, key=lambda a: q[(next_state, a)])
            q[(state, action)] += alpha * (R + gamma * q[(next_state, best_next_action)] - q[(state, action)])
            sum_of_rewards += R
            state = next_state
            path.append(state)
            if random.random() < epsilon:
                action = random.choice(actions)
            else:
                action = best_next_action
        rewards.append(sum_of_rewards)
        # print(sum_of_rewards)
        # draw_path(world, agent, path)
        # print('-----------------')
    return rewards, find_optimal_policy_from_queue(q)

def expected_sarsa(world, agent, alpha=0.1, gamma=0.9, epsilon=0.1, episodes=1000, R=-1):
    q = {}
    actions = range(4)
    for y in range(world.height):
        for x in range(world.width):
            for action in range(4):
                q[(State(x,y), action)] = 0
    action = random.choice(actions)
    rewards = []
    for _ in range(episodes):
        sum_of_rewards = 0
        state = State(agent.x, agent.y)
        path = [state]
        while not world.goal_test(state.x, state.y):
            next_state = state.get_actions(world)[action]
            best_next_action = max(actions, key=lambda a: q[(next_state, a)])
            sum_of_next_state_queue = sum([q[(next_state, a)] for a in actions]) 
            if sum_of_next_state_queue == 0:
                expected_next_action_value = 0
            else:
                expected_next_action_value = sum([q[(next_state, a)]*q[(next_state, a)]/sum_of_next_state_queue for a in actions]) #policy that its conditional probabilities is calculated based on q values.
            q[(state, action)] += alpha * (R + gamma * expected_next_action_value - q[(state, action)])
            sum_of_rewards += R
            state = next_state
            path.append(state)
            if random.random() < epsilon:
                action = random.choice(actions)
            else:
                action = best_next_action
        rewards.append(sum_of_rewards)
        # print(sum_of_rewards)
        # draw_path(world, agent, path)
        # print('-----------------')
    
    return rewards, find_optimal_policy_from_queue(q)


def dyna_Q(world, agent, alpha=0.1, gamma=0.9, epsilon=0.1, episodes=1000, R=-1, n=10):
    q = {}
    actions = range(4)
    for y in range(world.height):
        for x in range(world.width):
            for action in range(4):
                q[(State(x,y), action)] = 0
    action = random.choice(actions)
    rewards = []
    model = {}
    for _ in range(episodes):
        sum_of_rewards = 0
        state = State(agent.x, agent.y)
        path = [state]
        while not world.goal_test(state.x, state.y):
            next_state = state.get_actions(world)[action]
            best_next_action = max(actions, key=lambda a: q[(next_state, a)])
            q[(state, action)] += alpha * (R + gamma * q[(next_state, best_next_action)] - q[(state, action)])
            model[(state, action)] = (R, next_state)
            sum_of_rewards += R
            state = next_state
            path.append(state)
            if random.random() < epsilon:
                action = random.choice(actions)
            else:
                action = best_next_action
            for _ in range(n):
                (p_state,p_action) = random.choice(list(model.keys()))
                R, next_state = model[p_state, p_action]
                best_next_action = max(actions, key=lambda a: q[(next_state, a)])
                q[p_state, p_action] += alpha * (R + gamma * q[(next_state, best_next_action)] - q[p_state, p_action])
        rewards.append(sum_of_rewards)
        # print(sum_of_rewards)
        # draw_path(world, agent, path)
        # print('-----------------')
    return rewards, find_optimal_policy_from_queue(q)

def calculate_expected_rewards(world):
    expected_reward = {}
    distance_from_goal = [[abs(x - world.width + 1) + abs(y - world.height + 1) for x in range(world.width)] for y in range(world.height)]
    for y in range(world.height):
        for x in range(world.width):
            if world.get_obj(x, y) != 'O':
                actions = State(x, y).get_actions(world)
                for a in range(4):
                    next_state = actions[a]
                    expected_reward[(State(x, y), a)] = -distance_from_goal[next_state.y][next_state.x]
    return expected_reward

def value_iteration(gamma=0.9, theta = 0.001):
    expected_rewards = calculate_expected_rewards(world)
    V = {}
    for y in range(world.height):
        for x in range(world.width):
            if world.get_obj(x, y) != 'O':
                V[State(x, y)] = 0
    delta = float('inf')
    while delta > theta:
        delta = 0
        for state in V.keys():
                v = V[state]
                next_possible_actions = state.get_actions(world)
                V[state] = max([ expected_rewards[state, a] + gamma * V[next_possible_actions[a]] for a in range(4)]) # P(s'|s,a) = 1 for all s' in next_possible_actions
                delta = max(delta, abs(v - V[state]))
    optimal_policy = {}
    for state in V.keys():
        optimal_policy[state] = max(range(4), key=lambda a: V[state.get_actions(world)[a]])
    return optimal_policy

alpha = 0.1
R = -1
episodes = 2000
epsilon = 0.15
gamma = 0.9
draw_world(world, agent)
rewards_sarsa, policy_sarsa = sarsa(world, agent, alpha=alpha, R=R, episodes=episodes, gamma=gamma, epsilon=epsilon)
rewards_queue, policy_queue = queue(world, agent, alpha=alpha, R=R, episodes=episodes, gamma=gamma, epsilon=epsilon)
rewards_expected_sarsa, policy_expected_sarsa = expected_sarsa(world, agent, alpha=alpha, R=R, episodes=episodes, gamma=gamma, epsilon=epsilon)
rewards_dyna_Q, policy_dyna_queue = dyna_Q(world, agent, alpha=alpha, R=R, episodes=episodes, gamma=gamma, epsilon=epsilon)
plt.plot(rewards_sarsa, label='Sarsa')
plt.plot(rewards_queue, label='Queue')
plt.plot(rewards_expected_sarsa, label='Expected Sarsa')
plt.plot(rewards_dyna_Q, label='Dyna-Q')
plt.legend()
plt.show()

optimal_policy = value_iteration()
def find_path(world, agent, optimal_policy):
    path = []
    state = State(agent.x, agent.y)
    while world.goal_test(state.x, state.y) == False:
        if state in path:
            break
        path.append(state)
        state = state.get_actions(world)[optimal_policy[state]]
    return path

path = find_path(world, agent, optimal_policy)
path_sarsa = find_path(world, agent, policy_sarsa)
path_queue = find_path(world, agent, policy_queue)
path_expected_sarsa = find_path(world, agent, policy_expected_sarsa)
path_dyna_Q = find_path(world, agent, policy_dyna_queue)
print('Optimal policy')
draw_path(world, agent, path)
print('Sarsa')
draw_path(world, agent, path_sarsa)
print('Queue')
draw_path(world, agent, path_queue)
print('Expected Sarsa')
draw_path(world, agent, path_expected_sarsa)
print('Dyna-Q')
draw_path(world, agent, path_dyna_Q)



# for y in range(world.height):
#     for x in range(world.width):
#         if world.get_obj(x, y) == 'G':
#             print('G', end=' ')
#         elif world.get_obj(x, y) == 'O':
#             print('O', end=' ')
#         else:
#             print(optimal_policy[State(x, y)], end=' ')
#     print()