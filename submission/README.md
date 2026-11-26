We forecast hourly solar wind bulk speed for the next 72 hours using solar
wind plasma, magnetic field and energetic particle measurements from ACE.
The model encodes the preceding eight days of hourly and five-minute
observations, along with three earlier hourly windows spaced about one solar
rotation apart. It uses observation availability and time since the last
valid measurement to represent data gaps, and Carrington coordinates to
describe the observing geometry.

An attention-based recurrent decoder reads the encoded history and predicts
one speed increment per hour. It starts from the latest eligible hourly
SWEPAM speed, or 400 km/s if that measurement is unavailable. We trained
the model on historical ACE data using the tournament's TIMSE objective
and adjusted the final speed-increment layer for the submitted version.
At each cycle, the model fetches public NOAA ACE data, applies a three-hour
cutoff, and generates the forecast on CPU.
