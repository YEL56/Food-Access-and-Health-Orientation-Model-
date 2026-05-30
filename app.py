from mesa.visualization import Slider, SolaraViz, SpaceRenderer, make_plot_component
from mesa.visualization.components import AgentPortrayalStyle, PropertyLayerStyle

from model import FoodModel



# ------------------------------------------------------------
# Agent appearance
# ------------------------------------------------------------

def agent_portrayal(agent):
    if agent.day_health_stat == "healthy":
        color = "green"
    elif agent.day_health_stat == "unhealthy":
        color = "black"
    else:
        color = "gray"

    return AgentPortrayalStyle(
        x=agent.cell.coordinate[0],
        y=agent.cell.coordinate[1],
        color=color,
        marker="o",
        size=20,
        zorder=1,
    )


# ------------------------------------------------------------
# Property layer appearance
# red = UF-heavy / low HF
# blue = HF-heavy / high HF
# ------------------------------------------------------------

def propertylayer_portrayal(layer):
    if layer.name == "food_dist_layer":
        return PropertyLayerStyle(
            colormap="redblue",
            alpha=0.8,
            colorbar=True,
            vmin=0,
            vmax=1,
        )

    return PropertyLayerStyle(
        color="white",
        alpha=0.0,
        colorbar=False,
        vmin=0,
        vmax=1,
    )


def post_process(chart):
    chart = chart.properties(width=500, height=500)
    chart = chart.configure_legend(disable=True)
    return chart


# ------------------------------------------------------------
# GUI controls
# ------------------------------------------------------------

model_params = {
    "width": 50,                              # Users cannot touch these 
    "height": 50,
    "n_agents": 750,

    "intervention_start_day": Slider(
        "Intervention Start Day", value=30, min=1, max=100, step=1
    ),

    "norm_exposure_prob": Slider(
        "Norm Exposure Probability", value=0.3, min=0.0, max=1.0, step=0.05
    ),

    "delivery_fee_penalty_strength": Slider(
        "Delivery Fee Penalty Strength", value=0.5, min=0.0, max=1.0, step=0.05
    ),

    "mimicry_effect": Slider(
        "Mimicry Effect", value=0.01, min=0.0, max=0.05, step=0.005
    ),

    "own_outcome_strength": Slider(
        "Own Outcome Strength", value=0.01, min=0.0, max=0.05, step=0.005
    ),

    "access_weight": Slider(
        "Access Weight", value=0.5, min=0.0, max=1.0, step=0.05
    ),

    "access_boost": Slider(
        "Access Boost", value=0.005, min=0.0, max=0.02, step=0.001
    ),

    "norm_boost": Slider(
        "Norm Boost", value=0.005, min=0.0, max=0.02, step=0.001
    ),

    "delivery_radius": {
        "type": "Select",
        "value": 3,
        "values": [3, 8, 15],
        "label": "Delivery Radius",
    },

    "intervention_type": {
        "type": "Select",
        "value": "none",
        "values": ["none", "access", "norm", "both"],
        "label": "Intervention Type",
    },

    "norm_targeting": {
        "type": "Select",
        "value": "national",
        "values": ["national", "UF_heavy"],
        "label": "Norm Targeting",
    },

    "seed": Slider(
    "Random Seed", value=1, min=1, max=100, step=1
),   }


# ------------------------------------------------------------
# Model + renderer
# ------------------------------------------------------------

model = FoodModel()                                            # create the world (grid, agents, food layer, fee layer, params etc)

renderer = (
    SpaceRenderer(model, backend="altair")
    .setup_agents(agent_portrayal)
    .setup_propertylayer(propertylayer_portrayal)
)

renderer.draw_propertylayer()
renderer.draw_agents()

renderer.post_process = post_process


# ------------------------------------------------------------
# Page
# ------------------------------------------------------------

page = SolaraViz(
    model,
    renderer,
    components=[
        make_plot_component("Percent Healthy", page=1),
        make_plot_component("Percent Unhealthy", page=1),
        make_plot_component("Average Daily Eating Score", page=0),
    ],
    model_params=model_params,
    name="Food Access and Health Orientation Model | 🟢 Healthy  ⚫ Unhealthy  ⚪ No State",
    play_interval=150,
)

page 