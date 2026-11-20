This repository trains machine learning models to predict the hourly solar wind speed (SWS). The code trains an enoder-based model on only ACE data and then ACE and SDO data. The latter model uses a multimodal teacher using ACE and available AIA/HMI/EVE observations, then distills an ACE only student. This model is trained to compete in the [benchlab solar wind speed forecasting competition](https://benchlab.live/home). 

Here are some of the AIA observations that the teacher model is directly trained on:

<p align="center">
  <img src="figures/aia_channels.png" alt="cond_diff_data" width="95%" />
</p>

Below are time series predictions of the SWS: 

<p align="center">
  <img src="figures/speed_timeseries.png" alt="cond_diff_data" width="95%" />
</p>