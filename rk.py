import numpy as np
import matplotlib.pyplot as plt

# ODE solvers (Euler and 4th order Runge-Kutta) used by the Titan mission code.
# The mass-spring-damper below is just a simple test problem to check the
# solvers work before using them on the orbit.


# mass-spring-damper (msd) test problem from task 5
def state_deriv_msd(t,z):
    #Derivatives for a mass-spring-damper. z = [displacement, velocity]#

    m = 2.0    # mass, kg
    c = 0.1    # damping coefficient, N s/m
    k = 0.2    # spring stiffness, N/m

    dz1 = z[1]                           # dx/dt = v
    dz2 = -(c * z[1] + k * z[0]) / m     # dv/dt = -(c v + k x)/m

    dz = np.array([dz1, dz2])
    return dz


# Euler method - one step
def step_euler(state_deriv,t,dt,z):


    # Euler's update equation: next state = current state + dt * slope
    znext = z + dt * state_deriv(t, z)

    return znext


# 4th order Runge-Kutta method - one step
def step_rk(state_deriv,t,dt,z):

    # four estimates of the change over the step:
    # A uses the slope at the start, B and C use slopes at the midpoint,
    # D uses the slope at the end
    A= dt*(state_deriv(t,z))
    B= dt*(state_deriv(t+dt/2,z+A/2))
    C= dt*(state_deriv(t+dt/2,z+B/2))
    D= dt*(state_deriv(t+dt,z+C))

    # weighted average of the four, with the midpoint ones counted twice
    znext = z+ (A+2*B+2*C+D)/6

    return znext


def solve_ivp(state_deriv,t0,tend,dt,z0,method='RK',stop=None):
    #Solves an initial value problem from t0 to tend with a fixed time step.

    # Set initial conditions
    t = np.array([t0])
    z = z0

    # keep stepping until the time goes past tend
    # (so the last step can end slightly after tend)
    n=0
    while t[n] <= tend:
        # Increment by one time step and append to the time axis
        t = np.append(t,t[-1]+dt)

        # select which solver to use
        if method=='RK':
            znext = step_rk(state_deriv,t[n], dt, z[:,n])
        else:
            znext = step_euler(state_deriv,t[n], dt, z[:,n])

        # Append to the solution as a new column
        znext = znext[:,np.newaxis]
        z = np.append(z,znext,axis=1)

        n = n+1

        # early stop: check the new state and end the run if the condition is met
        if stop is not None and stop(t[n], z[:,n]):
            break

    return t, z


# Test code - solves the mass-spring-damper and plots it
if __name__ == '__main__':

    # Start time, end time, and time step in seconds
    t0 = 0
    tend = 100
    dt = 0.5

    # Initial state in m and m/s (pulled 10 m and released from rest)
    z0 = np.array([[10],[0]])

    # Run the solver
    [t,z] = solve_ivp(state_deriv_msd,t0,tend,dt,z0)

    # Plot the result
    plt.close('all')
    plt.figure(1)
    plt.plot(t, z[0,:],'blue')
    plt.plot(t, z[1,:],'red')
    plt.xlabel('Time, s')
    plt.ylabel('State Variables')
    plt.legend(['Displacement, m','Velocity, m/s'])
    plt.show()
