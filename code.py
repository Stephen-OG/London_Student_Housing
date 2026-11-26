# Final Clean Python Script for Submission
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  6 11:59:38 2025

@author: mac
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Data
df = pd.read_csv("data/rent_ads_rightmove_extended.csv")

# Clean Data
df["rent"] = pd.to_numeric(df["rent"])
df["BEDROOMS"] = pd.to_numeric(df["BEDROOMS"])
df["BATHROOMS"] = pd.to_numeric(df["BATHROOMS"])
df["avg_distance_to_nearest_station"] = pd.to_numeric(
    df["avg_distance_to_nearest_station"]
)
df_clean = df.dropna(
    subset=["rent", "BEDROOMS", "BATHROOMS", "avg_distance_to_nearest_station"]
)

# Derived Features
df_clean["shared_rent_per_person"] = df_clean["rent"] / (df_clean["BEDROOMS"] * 2)

# People per bathroom to be a whole number, Can’t have 4.37 people using a bathroom in real life.
df_clean['people_per_bathroom'] = np.ceil((df_clean['BEDROOMS'] * 2) / df_clean['BATHROOMS'])


# --- Figure 1: Line Plot - Rent per Bedroom ---
rent_per_bedroom = (
    df_clean.groupby("BEDROOMS")["shared_rent_per_person"].mean().reset_index()
)
plt.figure(figsize=(10, 6))
sns.lineplot(
    data=rent_per_bedroom,
    x="BEDROOMS",
    y="shared_rent_per_person",
    marker="o",
    color="dodgerblue",
)
plt.axhline(450, color="red", linestyle="--", label="Affordability Threshold (£450)")
plt.title("Average Rent per Bedroom by Property Size")
plt.xlabel("Number of Bedrooms")
plt.ylabel("Rent per Person (£)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("figure1_rent_per_bedroom.png")
plt.show()

# --- Figure 2: KDE Plot - Distribution of Shared Rent per Person ---
plt.figure(figsize=(10, 6))
sns.kdeplot(df_clean["shared_rent_per_person"], fill=True, color="skyblue")
plt.axvline(450, color="red", linestyle="--", label="£450 Threshold")
mean_rent = df_clean["shared_rent_per_person"].mean()
median_rent = df_clean["shared_rent_per_person"].median()
plt.axvline(mean_rent, color="green", linestyle="--", label=f"Mean (£{mean_rent:.0f})")
plt.axvline(
    median_rent, color="blue", linestyle="--", label=f"Median (£{median_rent:.0f})"
)
plt.xlim(0, 5000)
plt.title("Density of Shared Rent per Person")
plt.xlabel("Rent per Person (£)")
plt.ylabel("Density")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("figure2_density_shared_rent.png")
plt.show()

# --- Figure 3: Barplot and Line - Cheapest Areas vs Accessibility ---
top10 = (
    df_clean.groupby("subdistrict_code")
    .agg({"rent": "mean", "avg_distance_to_nearest_station": "mean"})
    .sort_values(by="rent")
    .head(10)
    .reset_index()
)
fig, ax1 = plt.subplots(figsize=(12, 6))
sns.barplot(data=top10, x="subdistrict_code", y="rent", palette="Blues", ax=ax1)
ax2 = ax1.twinx()
sns.lineplot(
    data=top10,
    x="subdistrict_code",
    y="avg_distance_to_nearest_station",
    color="red",
    marker="o",
    ax=ax2,
)
ax1.set_ylabel("Average Rent (£)")
ax2.set_ylabel("Distance to Station (km)")
ax1.set_title("Top 10 Cheapest Subdistricts and Their Accessibility")
ax1.set_xlabel("Subdistrict Code")
plt.tight_layout()
plt.savefig("figure3_top10_affordability_accessibility.png")
plt.show()

# --- Figure 4: Line Plot - People per Bathroom ---
people_per_bathroom_summary = (
    df_clean.groupby("BEDROOMS")["people_per_bathroom"].mean().reset_index()
)
plt.figure(figsize=(10, 6))
sns.lineplot(
    data=people_per_bathroom_summary,
    x="BEDROOMS",
    y="people_per_bathroom",
    marker="o",
    color="firebrick",
)
plt.axhline(
    4, color="grey", linestyle="--", label="Stress Threshold (4 People per Bathroom)"
)
plt.title("Total Occupants per Bathroom in Shared Rentals")
plt.xlabel("Number of Bedrooms")
plt.ylabel("People per Bathroom")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("figure4_people_per_bathroom.png")
plt.show()

# --- Figure 5: Heatmap of Correlations ---
features = [
    "rent",
    "shared_rent_per_person",
    "BEDROOMS",
    "BATHROOMS",
    "avg_distance_to_nearest_station",
]
corr_matrix = df_clean[features].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap="YlGnBu", fmt=".2f")
plt.title("Correlation Matrix of Rent Features")
plt.tight_layout()
plt.savefig("figure5_correlation_matrix.png")
plt.show()

# --- Summary Statistics Table ---
summary_stats_np = {
    'mean': np.round(df_clean[[
        "rent", "BEDROOMS", "BATHROOMS", 
        "avg_distance_to_nearest_station", 
        "shared_rent_per_person", "people_per_bathroom"
    ]].mean(), 2),
    
    'median': np.round(df_clean[[
        "rent", "BEDROOMS", "BATHROOMS", 
        "avg_distance_to_nearest_station", 
        "shared_rent_per_person", "people_per_bathroom"
    ]].median(), 2),
    
    'std': np.round(df_clean[[
        "rent", "BEDROOMS", "BATHROOMS", 
        "avg_distance_to_nearest_station", 
        "shared_rent_per_person", "people_per_bathroom"
    ]].std(), 2),
    
    'min': np.round(df_clean[[
        "rent", "BEDROOMS", "BATHROOMS", 
        "avg_distance_to_nearest_station", 
        "shared_rent_per_person", "people_per_bathroom"
    ]].min(), 2),
    
    'max': np.round(df_clean[[
        "rent", "BEDROOMS", "BATHROOMS", 
        "avg_distance_to_nearest_station", 
        "shared_rent_per_person", "people_per_bathroom"
    ]].max(), 2)
}

summary_stats_df = pd.DataFrame(summary_stats_np)
summary_stats_df.to_csv("summary_statistics_table.csv")