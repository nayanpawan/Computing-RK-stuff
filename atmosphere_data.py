import numpy as np
import pandas as pd

# Titan atmosphere model
# Reads a table of altitude vs density and gives the density at any altitude
# by interpolating between the data points.

# load altitude and density data from the text file (whitespace separated)
data = pd.read_csv('titan_atmosphere.txt', sep=r'\s+')
z0 = data.iloc[:, 0].values     # altitude above the surface, m
rh0 = data.iloc[:, 1].values    # air density at that altitude, kg/m^3


def atmospheric_profile(z):
    
    # turning z into an array means a list of heights can be passed in,
    # which is handy for the test table below
    z = np.atleast_1d(z)

    # start with all zeros, so any height outside the atmosphere stays at zero
    rho = np.zeros(len(z))

    for i in range(len(z)):
        # z0[-1] is the highest altitude in the data, which I take as the edge of the atmosphere
        if z[i] >= 0 and z[i] <= z0[-1]:
            # density drops off roughly exponentially with height, so instead of
            # interpolating density directly I linearly interpolate log(density)
            # and then take exp - this is the exponential interpolation
            rho[i] = np.exp(np.interp(z[i], z0, np.log(rh0)))
        else:
            # outside the atmosphere (below ground or above the data)
            rho[i] = 0

    return np.asarray(rho)



# Test code - only runs when this file is run directly
if __name__ == '__main__':

    # Generate a table
    print('Altitude (m) | Density (kg/m^3)')

    # Function accepts single values (-1 m checks the below-ground case)
    print(f'{-1:12.1e} | {atmospheric_profile(-1).item():.3e}')
    print(f'{0:12.1e} | {atmospheric_profile(0).item():.3e}')


    # Function also accepts multiple values as a list or NumPy array
    # (heights go up in powers of 10, and the last one is above the atmosphere)
    heights = [0.1,1,10,100,1e3,1e4,1e5,1e6,23e5]
    densities = atmospheric_profile(heights)
    for n, height in enumerate(heights):
        print(f'{height:12.1e} | {densities[n]:.3e}')
