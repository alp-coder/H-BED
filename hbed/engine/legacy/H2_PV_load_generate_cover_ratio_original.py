import numpy as np
import pandas as pd
import os

def generate_scenario(scenario_name, overlap_profile):
    np.random.seed(42)
    num_vehicles_total = 250
    mirai_share = 0.67
    num_mirai = int(num_vehicles_total * mirai_share)
    num_nexo = num_vehicles_total - num_mirai

    vehicle_types = {
        'Mirai': {'consumption': 0.0084, 'tank': 5.6},
        'Nexo': {'consumption': 0.0095, 'tank': 6.3}
    }
    daily_distance_range = (45, 70)
    hours_per_year = 8760
    hydrogen_demand_hourly = np.zeros(hours_per_year)
    days_in_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    day_of_year_to_month = np.repeat(np.arange(1, 13), days_in_month)

    vehicles = []
    vehicles += [{'type': 'Mirai', 'soc': np.random.uniform(0.4, 1.0), 'theta': np.random.beta(2, 3)} for _ in range(num_mirai)]
    vehicles += [{'type': 'Nexo', 'soc': np.random.uniform(0.4, 1.0), 'theta': np.random.beta(2, 3)} for _ in range(num_nexo)]

    target_min = 150
    target_max = 160

    for day in range(365):
        month = day_of_year_to_month[day]
        is_weekend = (day % 7 in [5, 6])
        weekend_modifier = 0.8 if is_weekend else 1.0
        daily_refill_profile = np.zeros(24)

        for vehicle in vehicles:
            vtype = vehicle['type']
            tank = vehicle_types[vtype]['tank']
            base_consumption = vehicle_types[vtype]['consumption']
            consumption = base_consumption * 1.15 if month in [1, 2, 12] else base_consumption
            distance = np.random.uniform(*daily_distance_range) * weekend_modifier
            h2_used = distance * consumption
            current_soc = vehicle['soc'] * tank
            new_soc = current_soc - h2_used
            vehicle['soc'] = new_soc / tank

            theta = vehicle['theta']
            if new_soc < (tank * theta):
                partial_fill_ratio = np.random.uniform(0.2, 0.8)
                target_soc = partial_fill_ratio * tank
                refill_amount = max(0, target_soc - new_soc)
                refill_hour = np.random.choice(24, p=overlap_profile)
                daily_refill_profile[refill_hour] += refill_amount
                vehicle['soc'] = target_soc / tank

        daily_total = daily_refill_profile.sum()
        if daily_total > 0 and (daily_total < target_min or daily_total > target_max):
            scaling_factor = ((target_min + target_max) / 2) / daily_total
            daily_refill_profile *= scaling_factor

        hydrogen_demand_hourly[day * 24:(day + 1) * 24] = daily_refill_profile

    df = pd.DataFrame({
        "Hydrogen_Load_kg_per_hour": hydrogen_demand_hourly
    })

    base_path = "C:\\Users\\user\\Desktop\\H2\\H2_Grid_Extention"
    os.makedirs(base_path, exist_ok=True)
    save_path = os.path.join(base_path, f"{scenario_name}_h2_kg.csv")
    df.to_csv(save_path, index=False)
    return save_path

# Hourly refill profiles for S1 to S3 (normalized to sum to 1)
profiles = {
    "S1": np.array([0.02]*6 + [0.04]*6 + [0.04]*6 + [0.02]*6),         # Daylight alignment     
    
    "S2": np.array([
        0.008, 0.008, 0.008, 0.008, 0.008, 0.008,   # 00-05
        0.025, 0.030, 0.040,                        # 06-08
        0.070, 0.080, 0.085, 0.085, 0.080, 0.070, 0.055,  # 09-15
        0.035, 0.025, 0.020, 0.018,                # 16-19
        0.012, 0.010, 0.010, 0.010                 # 20-23
    ]),    
    "S3": np.array([0.04]*6 + [0.015]*6 + [0.015]*6 + [0.04]*6),       # Night-biased demand
}

# Normalize profiles
for key in profiles:
    profiles[key] /= profiles[key].sum()

# Generate scenarios
scenario_paths = {}
for key, profile in profiles.items():
    scenario_paths[key] = generate_scenario(key, profile)

scenario_paths
