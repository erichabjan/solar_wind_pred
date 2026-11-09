This repository trains a multimodal teacher using ACE and available AIA/HMI/EVE observations, then distills an ACE only student. This model is trained to compete in the [benchlab solar wind speed forecasting competition](https://benchlab.live/home). 

Here are some of the AIA observations that the teacher model is trained on and the student learns how to create projections of during distillation:

<p align="center">
  <img src="figures/aia_channels_20130529_1200.png" alt="cond_diff_data" width="95%" />
</p>