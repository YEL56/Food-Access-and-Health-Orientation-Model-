import numpy as np
import mesa

from mesa.discrete_space import OrthogonalMooreGrid
from mesa.discrete_space.property_layer import PropertyLayer

from agents import FoodAgent


def average_daily_eating_score(model):                                                   # average daily_eating_score of entire population
    return np.mean([a.daily_eating_score for a in model.agents])


def percent_healthy(model):                                                              # share of healthy agents
    all_agents = list(model.agents)
    stats = [a.day_health_stat for a in model.agents if a.day_health_stat is not None]
    if not stats:
        return 0
    return stats.count("healthy") / len(stats)


def percent_unhealthy(model):                                                            # share of unhealthy agents
    all_agents = list(model.agents)
    stats = [a.day_health_stat for a in model.agents if a.day_health_stat is not None]
    if not stats:
        return 0
    return stats.count("unhealthy") / len(stats)


class FoodModel(mesa.Model):                                                                # world settings
    def __init__(
        self,
        width=50,
        height=50,
        n_agents=750,
        delivery_radius=3,                                                                 # delivery mobility choice parameter: 3, 8, or 15
        delivery_fee_penalty_strength=0.5,                                                 # how strongly fee_penalty matters                                    
        intervention_start_day=30,                                                         # intervention starts mid-run 
        intervention_type="none",                                                          # "none", "access", "norm", "both"
        norm_targeting="national",                                                         # norm intervention will randomly target select eligible agents from 
                                                                                           # whole grid "national" or only uf_heavy areas
        norm_exposure_prob=0.3,                                                            # how many people are exposed to norm intervention 
        access_boost=0.005,                                                                # access intervention gradually boosts HF availability in low-HF cells each day after activation
        norm_boost=0.005,                                                                  # norm intervention boosts ideal_HO +0.005
        mimicry_effect=0.01,                                                               # mimicry increases or decreases ideal_HO by 0.01 
        own_outcome_strength=0.01,                                                         # previous day's choice increases or decreases ideal_HO by 0.01 
        access_weight=0.5,                                                                 # how much food choice depends on food access/environment
        healthy_threshold=0.5,                                                             # a day is considered "healthy" when daily_eating_score >= 0.5
        seed=None,                                                                         
    ):
        super().__init__(seed=seed)

        if delivery_radius not in [3, 8, 15]:
            raise ValueError("delivery_radius must be one of these choice parameters: 3, 8, or 15")

        self.width = width
        self.height = height
        self.n_agents = n_agents

        self.delivery_radius = delivery_radius
        self.delivery_fee_penalty_strength = delivery_fee_penalty_strength

        self.intervention_start_day = intervention_start_day
        self.intervention_type = intervention_type

        self.norm_targeting = norm_targeting
        self.norm_exposure_prob = norm_exposure_prob
        self.access_boost = access_boost
        self.norm_boost = norm_boost

        self.mimicry_effect = mimicry_effect
        self.own_outcome_strength = own_outcome_strength

        self.access_weight = access_weight
        self.orientation_weight = 1 - access_weight

        self.healthy_threshold = healthy_threshold

        self.access_intervention_on = False
        self.norm_intervention_on = False

        self.grid = OrthogonalMooreGrid(
            (self.width, self.height),
            torus=False,
            capacity=1,
            random=self.random,
        )

        self.create_property_layers()
        self.create_agents()

        self.datacollector = mesa.DataCollector(
            model_reporters={
                "Average Daily Eating Score": average_daily_eating_score,               # average daily eating score (btw 0~1) per round
                "Percent Healthy": percent_healthy,
                "Percent Unhealthy": percent_unhealthy
            }
        )

    def create_property_layers(self):                               # create two property layers: (1) food (UF-HF) distribution layer (2) fee limitation layer 

        x_gradient = np.linspace(0.1, 0.9, self.width)                                 # Left side starts UF-heavy, right side starts HF-heavy.
        food_dist_layer = np.tile(x_gradient, (self.height, 1)).T                        # repeat for all vertical rows 

        self.food_dist_layer = food_dist_layer

        self.grid.add_property_layer(                                                # add grid to property layer 
            PropertyLayer.from_data("food_dist_layer", self.food_dist_layer)
        )

        fee_limit_gradient = np.linspace(1.0, 0.0, self.width)                       # Fee-limit layer:
                                                                                     # Left side = poor / fee-limited.
                                                                                     # Middle = partial fee limitation.
                                                                                     # Right side = rich / little or no fee limitation.
        fee_limit_layer = np.tile(fee_limit_gradient, (self.height, 1))

        self.fee_limit_layer = fee_limit_layer

        self.grid.add_property_layer(
            PropertyLayer.from_data("fee_limit_layer", self.fee_limit_layer)
        )

    def create_agents(self): 
        all_cells = list(self.grid.all_cells)                                        # get a list of all cells
        self.random.shuffle(all_cells)                                               # randomly arrange the cells with all cells 

        if self.n_agents > len(all_cells):                                           # if there are more agents then available cells
            raise ValueError(                                                       
                "n_agents cannot be greater than the number of cells when capacity=1"
            )

        for i in range(self.n_agents):                                               # i = cell number. repeat agent creation process many times 
            cell = all_cells[i]                                                      # pick one cell from (shuffled) cell list into the variable "cell"
            agent = FoodAgent(self, cell)                                                    # create agent and place on cell 
            agent.move_to(cell)

    def step(self):                                                                  # one day of the simulation
        for agent in self.agents:                                                    # freeze yesterday's health stat for all agents before today's choices begin
            agent.previous_day_health_stat = agent.day_health_stat                   

        if self.steps == self.intervention_start_day:                                # check: did we reach day of the intervention yet? if yes,
            self.activate_intervention()                                             # activate intervention

        if self.access_intervention_on:                                              # if access intervention is on -
            self.apply_access_intervention()                                         # access intervention continues gradually after activation

        self.agents.shuffle_do("step")                                               # agents go through the day - randomize agent activation 

        sample = list(self.agents)[0]                                                # for terminal tracking 
        print(f"Sample agent: day_health_stat={sample.day_health_stat}, ideal_HO={sample.ideal_HO:.3f}, eating_score={sample.daily_eating_score:.3f}")


        self.datacollector.collect(self)                                             
        healthy = sum(1 for a in self.agents if a.day_health_stat == "healthy")
        unhealthy = sum(1 for a in self.agents if a.day_health_stat == "unhealthy")
        print(f"Step {self.steps}: healthy={healthy}, unhealthy={unhealthy}")        # for checking if properly working in terminal - track healthy,unhealthy %

    def activate_intervention(self):                                                 # activate access intervention, norm intervention, or both

        if self.intervention_type == "access":
            self.access_intervention_on = True

        elif self.intervention_type == "norm":
            self.norm_intervention_on = True
            self.assign_norm_int_targets()                                           # for norm intervention, select which agents get intervention

        elif self.intervention_type == "both":
            self.access_intervention_on = True                                           
            self.norm_intervention_on = True
            self.assign_norm_int_targets()
        
    def apply_access_intervention(self):                                            # apply gradual access intervention
        food_dist = self.grid.food_dist_layer.data                                  # get the whole food distribution layer (low=UF heavy; high =HF heavy)

        low_HF_cells = food_dist < 0.5 

        food_dist[low_HF_cells] = np.minimum(                                       # at maximum access boost till 1 - can't go above
            food_dist[low_HF_cells] + self.access_boost,
            1.0,
        )
        self.grid.food_dist_layer.data[:] = food_dist
        
        self.grid.food_dist_layer.data = food_dist                                 # Save the updated food environment back into the grid.

    def assign_norm_int_targets(self):                                             # select agents targeted by norm intervention
        for agent in self.agents:
            x, y = agent.cell.coordinate
            home_HF = self.grid.food_dist_layer.data[y, x]                         # get HF/UF ratio in the cell of the agent in question
                                                                                

            if self.norm_targeting == "national":
                if self.random.random() < self.norm_exposure_prob:
                    agent.selected_for_norm = True

            elif self.norm_targeting == "UF_heavy":
                if home_HF < 0.5 and self.random.random() < self.norm_exposure_prob:
                    agent.selected_for_norm = True

            else:
                raise ValueError("norm_targeting must be 'national' or 'UF_heavy'")

    def get_accessible_HF(self, agent):                                             # how much HF can an agent access
        x, y = agent.cell.coordinate                                                # where does the agent live?
 
        weighted_HF_ratio = []                                                      # store adjusted_HF_ratio (due to distance + fee limit)
        access_weights = []                                                         # store access_weight

        # This is fixed by neighborhood location
        fee_limit_sensitivity = self.grid.fee_limit_layer.data[y, x]                # get this agent's fee sensitivity (left= highly sensitive, right = less so)

        for dx in range(-self.delivery_radius, self.delivery_radius + 1):           # check cells left & right of the agent 
            for dy in range(-self.delivery_radius, self.delivery_radius + 1):       # for every horizontal column (dx), tick through the vertical rows (dy). 
                                                                                    # this forms a full grid of coordinate pairs (dx, dy).
                distance = abs(dx) + abs(dy)                                        # calculate manhattan distance

                if distance > self.delivery_radius:                                 # if distance is beyond delivery radius, 
                    continue                                                        # ignore

                nx = x + dx                                                         # neighbor's x coordinates 
                ny = y + dy                                                         # neighbor's y coordinates

                if nx < 0 or nx >= self.width or ny < 0 or ny >= self.height:          # ignore cells outside map
                    continue

                HF_ratio = self.grid.food_dist_layer.data[ny, nx]                   # get HF ratio of the neighbor cell we're currently examining 

                access_weight_for_cell = 1.0                                        # for now, assume the cell counts fully

                if distance > 0: 
                    access_weight_for_cell = 1 - (                                      # how much access remains after distance penalty 
                        fee_limit_sensitivity                                           # poor (left side) vs. rich (right side) neighborhood
                        * self.delivery_fee_penalty_strength                            # how much penalty strength matters
                        * (distance / self.delivery_radius)                             # distance converted to 0~1 scale 
                    )

                    access_weight_for_cell = np.clip(access_weight_for_cell, 0, 1)      # fee penalty reduces how much distant cells matter, not their HF/UF composition

                weighted_HF_ratio.append(HF_ratio * access_weight_for_cell)             # calculate then add to this: weighted_HF_ratio = []  
                access_weights.append(access_weight_for_cell)                           # calculate then add to this: access_weights = []  

        if not access_weights or sum(access_weights) == 0:                             
            return self.grid.food_dist_layer.data[y, x]                                 # return effective accessible delivery radius

        return sum(weighted_HF_ratio) / sum(access_weights)

    def get_neighbor_agents(self, agent):                                              # get neighbors for mimicry
        neighbor_cells = agent.cell.get_neighborhood(                                   
            radius=1,                                                                  # the eight neighbors around the agent
            include_center=False,
        )

        neighbors = []                                                                 #                                       here          

        for cell in neighbor_cells:                                                    # among neighbors                        ⇡
            neighbors.extend(cell.agents)                                              # get cells with neighbors add them -----
 
        return neighbors