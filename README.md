# Household Appliance Energy Disaggregation

My Final Year Project focused on using aggregate electrical data to predict which household appliances are ON or OFF over time.

## Overview

This project explores a NILM-style machine learning pipeline built from real appliance energy data. Instead of measuring each appliance separately at inference time, the idea was to work from aggregate electrical signals and predict appliance states in fixed time windows.

A big part of the work was not just modelling, but dealing with the messy reality around the data — logging, alignment, preprocessing, windowing, and evaluation.

## Problem Framing

I treated the task as a **window-level multi-label classification** problem:

- **Input:** engineered features from a 2-second aggregate signal window
- **Output:** a multi-label ON/OFF prediction across appliance classes

So this is not waveform reconstruction. It’s more about practical state prediction from aggregate features.

## What I Built

- data cleaning and manifest building
- row-level label construction from event logs
- 2-second windowing and feature engineering
- baseline model comparison
- final ExtraTrees-based modelling and evaluation
- single vs multi-appliance scenario analysis

## Why 2-Second Windows?

I used 2-second non-overlapping windows as a practical balance.

They were long enough to capture useful appliance behaviour, but still short enough to keep some timing resolution around ON/OFF changes. It wasn’t perfect, but it gave me a workable middle ground between signal detail and model simplicity.

## Main Takeaway

The clearest result was that performance was noticeably better on **single-appliance scenarios** than on **multi-appliance overlap scenarios**, which honestly makes sense for this kind of problem. Once multiple appliances overlap, the aggregate signal becomes harder to separate cleanly.

## Tech Stack

- Python
- Pandas
- Scikit-learn
- Jupyter Notebook
- Parquet / tabular data workflow

## What I Learned

This project taught me that applied ML is usually less about picking a fancy model and more about handling messy data properly, defining the problem clearly, and evaluating results in a way that’s actually fair.

It also helped me understand how easy it is for a pipeline to look “fine” on paper while hiding issues in alignment, label construction, or scenario design.

## Notes

This repository focuses on the modelling pipeline I worked on directly. Large raw files, intermediate artifacts, and unrelated project components were left out to keep the repo cleaner and easier to browse.

## Acknowledgements

Thanks to my FYP supervisor, **Mr Joseph Chan**, and the teammates/collaborators involved in data collection and experimentation.
