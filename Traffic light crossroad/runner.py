import traci
import sumolib
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import os
from datetime import datetime

#Stochastic Traffic Demand Generation
#stress testing by changing load and might later add "rush hour" where one direction is more common

SUMO_CMD = ["sumo", "-c", "tlcrossroad.sumocfg", "--no-step-log", "true", "-W", "true"] #Change sumo-gui to sumo for no gui

load = 0.3  # Probability of vehicle generation at each step

TRAFFICLIGHT_ID = "J1"
ROUTE_IDS = ["north_to_east", "north_to_south", "north_to_west", "east_to_north", "east_to_south", "east_to_west", "south_to_north", "south_to_east", "south_to_west", "west_to_north", "west_to_east", "west_to_south"]

PHASE_EW_GREEN = 0
PHASE_EW_YELLOW = 1
PHASE_NS_GREEN = 2
PHASE_NS_YELLOW = 3

YELLOW_DURATION = 3

from collections import deque

class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 64)
        self.output = nn.Linear(64, output_dim)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.output(x)
    
    #Memory
class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
    
    def __len__(self):
        return len(self.buffer)



class TrafficStrategy():
    """
    Base class for traffic light strategies.
    """

    def decide(self, state_vectors):
        """
        Input: current state of interstion
        Output: The desired phase
        """
        pass

class FixedTimeStrategy(TrafficStrategy):
    """
    A traffic light strategy that alternates phases at fixed intervals.
    """

    def __init__(self, phase_time=25):
        self.phase_time = phase_time

    def decide_phase(self, state_vectors, current_phase):
        total_cycle = self.phase_time * 2


        current_time = traci.simulation.getTime()
        #print(current_time)

        cycle_position = current_time % total_cycle
        #print(cycle_position)

        if cycle_position < self.phase_time:
            #print(f"current cycle position is {cycle_position} and total cycle is {total_cycle}, returning NS green")
            return PHASE_NS_GREEN
        else:
            #print(f"current cycle position is {cycle_position} and total cycle is {total_cycle}, returning EW green")
            return PHASE_EW_GREEN



class MaxPressureStrategy(TrafficStrategy):
    """
    A traffic light strategy that prioritizes the direction with the maximum queue length.
    """

    def decide_phase(self, state_vectors, current_phase):
        ns_score = state_vectors[1] + state_vectors[7]  # East-West lanes
        ew_score = state_vectors[3] + state_vectors[5]  # North-South lanes

        if ns_score > ew_score:
            return PHASE_NS_GREEN
        elif ew_score > ns_score:
            return PHASE_EW_GREEN
        else:
            return None

class DQNStrategy(TrafficStrategy):
    def __init__(self, input_dim, output_dim, model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DQN(input_dim, output_dim).to(self.device)
        self.optimiser = optim.Adam(self.model.parameters(), lr=0.001)
        self.memory = ReplayBuffer()
        self.loss_fn = nn.MSELoss()

        #Hyperparameters
        self.epsilon = 1.0 #Exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.99995
        self.gamma = 0.99
        self.batch_size = 64

        self.lossPrintTracker = 0
        self.averageLossTracker = 0
        self.averageRewardTracker = 0

        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
            print(f"Loaded model {model_path}")

    
    def decide_phase(self, state_vectors, current_phase):
        if random.random() < self.epsilon:
            action = random.choice([0,1])
        else:
            state_t = torch.FloatTensor(state_vectors).to(self.device)
            with torch.no_grad():
                q_values = self.model(state_t)
            action = torch.argmax(q_values).item()
        
        if action==0:
            return PHASE_EW_GREEN
        else:
            return PHASE_NS_GREEN
    
    def train_model(self, rewardTracker=None):
        if len(self.memory) < self.batch_size:
            return None
        
        batch = self.memory.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        curr_q = self.model(states).gather(1, actions)
        with torch.no_grad():
            next_q = self.model(next_states).max(1)[0].unsqueeze(1)
        target_q = rewards+(self.gamma*next_q*(1-dones))

        loss = self.loss_fn(curr_q, target_q)

        self.optimiser.zero_grad()
        loss.backward()
        self.optimiser.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        self.lossPrintTracker+= 1
        self.averageLossTracker += loss.item()
        self.averageRewardTracker += rewardTracker

        checkSteps = 10000
        if self.lossPrintTracker%checkSteps==0:
            print(f"Step: {self.lossPrintTracker}\nLoss: {self.averageLossTracker/checkSteps}\nEpsilon: {self.epsilon}\nReward: {self.averageRewardTracker/checkSteps}")
            self.averageLossTracker = 0.0
            self.averageRewardTracker = 0.0
    
    def save_model(self, path):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimiser_state_dict': self.optimiser.state_dict(),
            'epsilon': self.epsilon
        }, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path, test=False):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimiser.load_state_dict(checkpoint['optimiser_state_dict'])
        self.epsilon = checkpoint['epsilon']

        if test:
            self.epsilon=0.0

        print(f"Model loaded from {path} with epsilon {self.epsilon:.5f}")
        

class TrafficController:
    def __init__(self, strategy: TrafficStrategy):
        self.strategy = strategy
        self.yellow_counter = 0
        self.waiting_for_yellow = False
        self.target_phase = None
        self.current_step = 0

        self.prev_state = None
        self.prev_action = None

        self.cumulative_wait = 0
        self.cumulative_co2 = 0

        traci.trafficlight.setProgram(TRAFFICLIGHT_ID, "0")
        traci.trafficlight.setPhaseDuration(TRAFFICLIGHT_ID, 91000000)

        self.route_ids = ROUTE_IDS


        self.stability_penalty_meter = 0

        self.metrics = {
            "waiting_times": [], #Total waiting time per step
            "co2_emissions": [], #Total CO2 per step
            "queue_lengths": [], #Max queue length per step
            "rewards": []
        }
    
    def get_state_vectors(self):
        controlled_lanes = sorted(list(set(traci.trafficlight.getControlledLanes(TRAFFICLIGHT_ID))))

        state_vectors = []

        for lane_id in controlled_lanes:
            halt = traci.lane.getLastStepHaltingNumber(lane_id)
            total = traci.lane.getLastStepVehicleNumber(lane_id)

            #Normalisation

            COUNT_TYPE="normalised"

            if COUNT_TYPE=="normalised":
                state_vectors.append(calculateLogScaling(halt, 5.0))
                state_vectors.append(calculateLogScaling(total, 5.0))
            else:
                state_vectors.append(halt)
                state_vectors.append(total)
        
        current_phase = traci.trafficlight.getPhase(TRAFFICLIGHT_ID)
        normalised_phase = current_phase/3.0
        state_vectors.append(normalised_phase)
        #print(np.array(state_vectors, dtype=np.float32))
        return np.array(state_vectors, dtype=np.float32)
    
    def calculate_reward(self, current_phase, desired_phase):
        controlled_lanes = traci.trafficlight.getControlledLanes(TRAFFICLIGHT_ID)

        total_wait = 0
        total_co2 = 0
        max_wait_lane = 0

        for lane in controlled_lanes:
            #Efficiency
            lane_wait = traci.lane.getWaitingTime(lane)
            total_wait += lane_wait

            #Sustainaibility (CO2 in mg)
            lane_co2 = traci.lane.getCO2Emission(lane)
            total_co2 += lane_co2

            #Fairness (should not neglect lane for too long)
            if lane_wait > max_wait_lane:
                max_wait_lane = lane_wait   
        
        self.cumulative_wait += total_wait
        self.cumulative_co2 += total_co2

        #Reduce confusion
        changeLightCost = 50
        if (current_phase == PHASE_EW_GREEN and desired_phase == PHASE_NS_GREEN) or (current_phase == PHASE_NS_GREEN and desired_phase == PHASE_EW_GREEN):
            self.stability_penalty_meter += changeLightCost
        elif self.stability_penalty_meter > 1:
            self.stability_penalty_meter *= 0.9
        else:
            self.stability_penalty_meter = 0

        penalty_efficiency = calculateLogScaling(total_wait, 100.0)#total_wait / 100.0
        penalty_sustainability = calculateLogScaling(total_co2, 10000.0)# total_co2/10000.0
        penalty_fairness = calculateLogScaling(max_wait_lane**2, 100.0)#(max_wait_lane**2)/100.0
        penalty_confusion = calculateLogScaling(self.stability_penalty_meter**2, 500)#self.stability_penalty_meter
        

        
        #penalty_switching = 100.0 if current_phase != desired_phase else 0

        #Prevent exploding penalties

        #penalty_efficiency = max(1000, penalty_efficiency)



        #print(f"Efficiency penalty: {penalty_efficiency}\nSustainability penalty: {penalty_sustainability}\nFairness penalty: {penalty_fairness} \nConfusion penalty: {penalty_confusion}")

        reward = -(penalty_efficiency+penalty_sustainability+penalty_fairness+penalty_confusion)

        #print(f"Total reward: {reward}")
        self.metrics['rewards'].append(reward)
        return reward
    
    def step(self, is_testing=False):
        self.current_step += 1

        current_state = self.get_state_vectors()
        current_phase = traci.trafficlight.getPhase(TRAFFICLIGHT_ID)

        if self.waiting_for_yellow:
             # If transitioning, force the desired phase to be the target
            desired_phase = self.target_phase
        elif self.current_step % 5 == 0:
            desired_phase = self.strategy.decide_phase(current_state, current_phase)
        else:
            desired_phase = current_phase

        #For ML
        reward = self.calculate_reward(current_phase, desired_phase)

        if not is_testing:
            if isinstance(self.strategy, DQNStrategy) and self.prev_state is not None:
                action_int = 0 if self.prev_action == PHASE_EW_GREEN else 1
                self.strategy.memory.push(self.prev_state, action_int, reward, current_state, False)

                self.strategy.train_model(reward)
        
        self.prev_state = current_state
        self.prev_action = desired_phase

        if self.waiting_for_yellow:
            self.yellow_counter += 1
            if self.yellow_counter >= YELLOW_DURATION:
                traci.trafficlight.setPhase(TRAFFICLIGHT_ID, self.target_phase)
                traci.trafficlight.setPhaseDuration(TRAFFICLIGHT_ID, 91000000)
                self.waiting_for_yellow = False
                #print(f" -> Switched to phase {self.target_phase} (Green)")

        elif current_phase != desired_phase and not self.waiting_for_yellow:
            if current_phase == PHASE_EW_GREEN and desired_phase == PHASE_NS_GREEN:
                traci.trafficlight.setPhase(TRAFFICLIGHT_ID, PHASE_EW_YELLOW)
                traci.trafficlight.setPhaseDuration(TRAFFICLIGHT_ID, 91000000)
                self.target_phase = PHASE_NS_GREEN
                self.waiting_for_yellow = True
                self.yellow_counter = 0
                ##print(f"Logic: NS({state[3]+state[5]:.1f}) -> EW({state[1]+state[7]:.1f}) | Yellow On")
            elif current_phase == PHASE_NS_GREEN and desired_phase == PHASE_EW_GREEN:
                traci.trafficlight.setPhase(TRAFFICLIGHT_ID, PHASE_NS_YELLOW)
                traci.trafficlight.setPhaseDuration(TRAFFICLIGHT_ID, 91000000)
                self.target_phase = PHASE_EW_GREEN
                self.waiting_for_yellow = True
                self.yellow_counter = 0
                #print(f"Logic: EW({state[1]+state[7]:.1f}) -> NS({state[3]+state[5]:.1f}) | Yellow On")
        
        #Logging
        step_total_wait = 0
        step_total_co2 = 0
        step_max_queue = 0

        controlled_lanes = traci.trafficlight.getControlledLanes(TRAFFICLIGHT_ID)
        for lane in controlled_lanes:
            step_total_wait += traci.lane.getWaitingTime(lane)
            step_total_co2 += traci.lane.getCO2Emission(lane)
            q_len = traci.lane.getLastStepHaltingNumber(lane)
            if q_len > step_max_queue:
                step_max_queue = q_len
        
        self.metrics["waiting_times"].append(step_total_wait)
        self.metrics["co2_emissions"].append(step_total_co2)
        self.metrics["queue_lengths"].append(step_max_queue)




def run_simulation(strategy_type="fixed", seed=1, max_steps=1000, file_name="__NEWFILE__", test_mode = False):
    MAX_STEPS = max_steps

    MODEL_FILENAME = None

    if file_name == "__NEWFILE__":
        MODEL_FILENAME = (f"traffic_dqn_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.pth")
    else:
        MODEL_FILENAME = file_name

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    traci.start(SUMO_CMD)

    STRATEGY=None
    if strategy_type == "fixed":
        STRATEGY = FixedTimeStrategy()
    elif strategy_type == "maxPressure":
        STRATEGY = MaxPressureStrategy()
    elif strategy_type == "dqn":
        testing = True
        STRATEGY = DQNStrategy(input_dim= (len(sorted(list(set(traci.trafficlight.getControlledLanes(TRAFFICLIGHT_ID)))))*2)+1, output_dim=2, model_path=MODEL_FILENAME)
    else:
        print(f"Invalid strategy {strategy_type}. Using fixed.")
        STRATEGY = FixedTimeStrategy()

    

    #STRATEGY = MaxPressureStrategy() 
    #STRATEGY = FixedTimeStrategy()
    
    print(f"DEBUG: Input Dimension is {len(sorted(list(set(traci.trafficlight.getControlledLanes(TRAFFICLIGHT_ID)))))*2}") 

    controller = TrafficController(STRATEGY)
    step = 0
 
    while step < MAX_STEPS:
        controller.step()
        traci.simulationStep()

        if random.random()<load:
            route_id = random.choice(ROUTE_IDS)
            vehicle_id = f"car_{step}_{route_id}"
            try:
                traci.vehicle.add(vehID=vehicle_id, routeID=route_id, typeID="car")
            except traci.TraCIException:
                pass

        if step > 0 and step%1000 == 0:
            if isinstance(controller.strategy, DQNStrategy):
                controller.strategy.save_model(MODEL_FILENAME)
                print(f"Step {step}: Model saved to {MODEL_FILENAME}")
        step+=1
    
    print(f"Simulation Ended.")
    print(f"Total Waiting Time: {controller.cumulative_wait:.2f}")
    print(f"Total CO2 Emission: {controller.cumulative_co2:.2f}")

    traci.close()
    return controller.metrics

def save_metrics_to_file(metrics, strategy_name):
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    chunk_size = 100

    if not os.path.exists("logs"):
        os.makedirs("logs")
    
    for metric_name, values in metrics.items():
        filename = f"logs/{strategy_name}-{metric_name}-{timestamp}.txt"

        averaged_values = []

        for i in range(0, len(values), chunk_size):
            chunk = values[i: i+chunk_size]
            if chunk:
                average = sum(chunk)/len(chunk)
                averaged_values.append(average)
        
        try:
            with open(filename, "w") as f:
                for value in averaged_values:
                    f.write(f"{value}\n")

            print(f"Saved: {filename}")

        except IOError as e:
            print(f"ERROR WRITING TO FILE {e}")
        
def calculateLogScaling(x, x_max, eps=1e-8):
    x_max = max(abs(x_max), eps)
    return np.clip(
        np.sign(x) * np.log1p(abs(x)) / np.log1p(x_max),-1.0, 1.0
    )

if __name__=="__main__":
    strategies = ["fixed", "maxPressure", "dqn"]
    stepsToSimulate = 5000

    testStrategy = strategies[2]
    gatherResults = True

    if gatherResults:
        for strategy in strategies:
            print(f"--------- SIMULATION: {strategy} --------------")

            raw_data = run_simulation(strategy, seed=1, max_steps=stepsToSimulate, file_name="tmodelmediumTraffic.pth", test_mode=True)
            save_metrics_to_file(raw_data, strategy)

            print(f"---------FINISHED SIMULATION {strategy}--------")

            
        data = run_simulation(strategy_type="fixed", seed=1)
    else:
        data = run_simulation(strategy_type=testStrategy, max_steps=10000000)
    
