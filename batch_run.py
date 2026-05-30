import pandas as pd

from model import FoodModel


results = []

delivery_radii = [3, 8, 15]
interventions = ["none", "access", "norm", "both"]

n_seeds = 3
n_steps = 150


for delivery_radius in delivery_radii:                      # for each value from delivery radii (3, 8, 15)
    for intervention in interventions:                      # match with each intervention type 
        for seed in range(1, n_seeds + 1):                  # and inside that, 30 seeds 
 
            model = FoodModel(                              # each run of the model tests one delivery radius, one intervention, one seed
                delivery_radius=delivery_radius,
                intervention_type=intervention,
                seed=seed,
            )

            for _ in range(n_steps):                        # run for 200 days
                model.step()

            final_percent_healthy = (                       # track number of healthy agents
                sum(
                    1
                    for a in model.agents
                    if a.day_health_stat == "healthy"
                )
                / model.n_agents
            )

            final_percent_unhealthy = (                    # track number of unhealthy agents
                sum(
                    1
                    for a in model.agents
                    if a.day_health_stat == "unhealthy"
                )
                / model.n_agents
            )

            final_average_score = (                                 # track average eating score
                sum(a.daily_eating_score for a in model.agents)
                / model.n_agents
            )
 
            results.append(                                         # add to results list above
                {
                    "delivery_radius": delivery_radius,
                    "intervention": intervention,
                    "seed": seed,
                    "percent_healthy": final_percent_healthy,
                    "percent_unhealthy": final_percent_unhealthy,
                    "average_daily_eating_score": final_average_score,
                }
            )

 
results_df = pd.DataFrame(results)                             

results_df.to_csv(
    "batch_run_results.csv",
    index=False,
)

print(results_df.head())
print()
print("Saved to batch_run_results.csv")