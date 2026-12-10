import numpy as np
import pandas as pd
from rk import solve_ivp
from atmosphere_data import atmospheric_profile
import matplotlib.pyplot as plt

# Aerocapture at Titan: finds the entry angle beta that makes the craft
# end up with a 9000 km apoapsis after its first pass through the atmosphere.

# constants
m=2000          # spacecraft mass, kg
G = 6.674e-11       # gravitational constant, m^3/(kg s^2)
M = 1.3452e23        # mass of Titan, kg
GM = G*M            # Titan's gravitational parameter, m^3/s^2
R=2574e3        # Titan's radius, m
Cd=1.2          # drag coefficient
A=14            # reference area for drag, m^2
x0=12e6         # starting x position, m (measured from Titan's centre)
y0=2e6          # starting y position, m
V=-6.5e3        # entry speed, m/s (negative so the craft heads towards Titan, in -x)


def state_deriv_titan(t, z):
    #Derivatives for the craft's motion around Titan, with gravity and drag.


    x = z[0]
    y = z[1]
    vx = z[2]
    vy = z[3]

    # distance from Titan's centre, altitude, speed and air density
    r = np.sqrt(x**2 + y**2)
    h = r - R
    v = np.sqrt(vx**2 + vy**2)
    rho = atmospheric_profile(h)[0]     # [0] because atmospheric_profile returns an array

    # the two 2nd order equations (x and y) split into four 1st order ODEs
    # acceleration = gravity (inverse square, pointing at Titan's centre)
    #              + drag (0.5 rho v^2 Cd A, pointing opposite the velocity)

    dx = vx
    dy = vy
    dvx = -GM*x/r**3 - 0.5*Cd*A*rho*v*vx/m
    dvy = -GM*y/r**3 - 0.5*Cd*A*rho*v*vy/m

    return np.array([dx, dy, dvx, dvy])


# stop condition for solve_ivp: True once the craft is below the surface,
# so crashed runs end straight away instead of wasting sim time
def hit_titan(t, z):
    r = np.sqrt(z[0]**2 + z[1]**2)
    return r < R


# initial state for a given flight path angle beta (radians)
# beta tilts the entry velocity away from the -x direction
# returned as a column vector because solve_ivp needs shape (4, 1)
def initial_state(beta):
    return np.array([[x0], [y0], [V*np.cos(beta)], [-V*np.sin(beta)]])


# def apoapsis_altitude(beta,dt=1):
#     #Apoapsis altitude (m) after aerocapture for entry angle beta.

#     # simulate the whole path: t from 0 to 40000 s with a dt s time step/ default of 1
#     t, z = solve_ivp(state_deriv_titan, 0, 40000, dt, initial_state(beta), stop=hit_titan)
#     r = np.sqrt(z[0]**2 + z[1]**2)

#     # check if the satellite has crashed by the end of the sim
#     if r[-1] < R:
#         print(f'  beta = {np.degrees(beta):.4f} deg: crashed')
#         return 0

#     # apoapsis = furthest point after periapsis (the closest point)
#     rv = z[0]*z[2] + z[1]*z[3]        # same sign as dr/dt
#     i_peri = np.argmax(rv > 0)         # first point moving outwards = first periapsis
#     i_apo = i_peri + np.argmax(rv[i_peri:] < 0)   # first point moving inwards = apoapsis

#     # if the furthest point is the last point then it never turned back,
#     # so either the sim time wasn't long enough or the craft escaped
#     if i_apo == len(r) - 1:
#         print(f'  beta = {np.degrees(beta):.4f} deg: apoapsis not reached (escaped or tend too short)')

#     return r[i_apo] - R


def exited_atmosphere(t, z):
    r = np.sqrt(z[0]**2 + z[1]**2)
    rv = z[0]*z[2] + z[1]*z[3]          # same sign as dr/dt, > 0 means moving outwards
    return (r - R > 2200000 and rv > 0) or r < R

def orbital_elements(z):
    
    x, y, vx, vy = z
    r = np.sqrt(x**2 + y**2)
    v = np.sqrt(vx**2 + vy**2)
    eps = v**2/2 - GM/r                  # specific orbital energy, J/kg
    h = x*vy - y*vx                      # specific angular momentum (r x v), m^2/s
    e = np.sqrt(1 + 2*eps*h**2/GM**2)    # eccentricity
    a = -GM/(2*eps)                      # semi-major axis, m
    return a, e, a*(1 + e), a*(1 - e)


def apoapsis_altitude(beta, dt=1):
    
    # simulate until atmospheric exit (40000 s is only an upper limit)
    t, z = solve_ivp(state_deriv_titan, 0, 40000, dt, initial_state(beta),
                     stop=exited_atmosphere)
    z_exit = z[:, -1]                    # state at atmospheric exit

    # crashed during the pass
    if np.hypot(z_exit[0], z_exit[1]) < R:
        print(f'  beta = {np.degrees(beta):.4f} deg: crashed')
        return 0

    a, e, r_a, r_p = orbital_elements(z_exit)

    # e >= 1 means not enough energy was lost - hyperbolic, so it escapes
    if e >= 1:
        print(f'  beta = {np.degrees(beta):.4f} deg: escaped (e = {e:.3f})')
        return np.inf

    return r_a - R

def find_beta(H, beta0, beta1, tol=1e2, max_iter=20):
    #Secant method to find the beta that gives an apoapsis altitude of H.

    # error = how far each guess's apoapsis is from the target
    f0 = apoapsis_altitude(beta0) - H
    f1 = apoapsis_altitude(beta1) - H

    for i in range(max_iter):
        # if both errors are equal the secant step divides by zero, so give up
        if f1 == f0:
            print('secant failed: f1 = f0')
            return beta1

        # secant step: draw a straight line through the last two (beta, error)
        # points and take where it crosses zero as the next guess
        beta2 = beta1 - f1*(beta1 - beta0)/(f1 - f0)
        f2 = apoapsis_altitude(beta2) - H
        print(f'iter {i}: beta = {np.degrees(beta2):.4f} deg, error = {f2/1e3:.3f} km')

        # close enough to the target, so return this beta
        if abs(f2) < tol:
            return beta2

        # shift the guesses along for the next iteration
        beta0, f0 = beta1, f1
        beta1, f1 = beta2, f2

    print('did not converge')
    return beta2


# runs one full trajectory for a given beta (time step and end time can be changed)
def simulate(beta, dt=1, tend=40000):
    t, z = solve_ivp(state_deriv_titan, 0, tend, dt, initial_state(beta), stop=hit_titan)
    return t, z


if __name__ =='__main__':


    # beta_test = np.radians(4.883188968659777)
    # apo_ref = apoapsis_altitude(beta_test, 0.25)          # reference solution

    # dts = np.geomspace(0.5, 60, 25)                       # 25 values evenly spaced on a log axis
    # errors = []
    # for dt in dts:
    #     apo = apoapsis_altitude(beta_test, dt)
    #     errors.append(abs(apo - apo_ref) / 1e3)           # km
    #     print(f'dt = {dt:.2f}: error = {errors[-1]:.4f} km', flush=True)
    # errors = np.array(errors)

    # plt.figure()
    # plt.loglog(dts, errors, 'o-')
    # plt.axhline(1, color='r', linestyle='--', label='1 km tolerance')
    # plt.xlabel('dt, s'); plt.ylabel('|apoapsis error|, km')
    # plt.grid(True, which='both'); plt.legend()
    # plt.savefig('convergence.png', dpi=300)
    # plt.show()

    H = 9000e3          # target apoapsis altitude, m (9000 km)
    prev_beta = None
    prev_apo = 0


    # coarse scan over beta to find two values either side of the target
    # (this narrow range came from earlier, wider sweeps)
    for beta_deg in np.arange(4.880, 4.890, 0.0005):
        apo = apoapsis_altitude(np.radians(beta_deg))
        print(f'{beta_deg:.4f} deg -> {apo/1e3:.3f} km')

        # once the apoapsis goes above H (and the previous run didn't crash),
        # the answer is between the previous beta and this one, so stop scanning
        if apo > H and prev_apo > 0:
            break
        prev_beta = beta_deg
        prev_apo = apo

    # refine using the secant method, starting from the two bracketing values
    beta = find_beta(H, np.radians(prev_beta), np.radians(beta_deg))
    print('beta =', np.degrees(beta), 'deg')

    # can be uncommented to check the orbit for a specific beta without re-running the search
    #beta = np.radians(4.883374480677808)

    # longer run (80000 s) so the plot shows more of the orbit after capture
    t, z = solve_ivp(state_deriv_titan, 0, 80000, 1, initial_state(beta), stop=hit_titan)
    # apoapsis error in km compared to the 9000 km target (handy to check in the debugger)
    error=apoapsis_altitude(beta)/1000-9000

    # plot Titan and the trajectory
    plt.figure()
    theta = np.linspace(0, 2*np.pi, 500)
    plt.fill(R*np.cos(theta)/1e3, R*np.sin(theta)/1e3, color='orange', label='Titan')
    plt.plot(z[0]/1e3, z[1]/1e3, label=f'β = {np.degrees(beta):.3f}°')
    plt.axis('equal')
    plt.xlabel('x, km')
    plt.ylabel('y, km')
    plt.legend()
    plt.show()

    # Earlier plot: trajectories for a range of beta values,
    # used to find roughly which beta gives capture instead of a crash or escape
    # plt.figure()

    # # draw Titan as a filled orange circle
    # theta = np.linspace(0, 2*np.pi, 500)
    # plt.fill(R*np.cos(theta)/1e3, R*np.sin(theta)/1e3, color='orange', label='Titan')

    # for beta_deg in [3,4,4.5,4.8,4.9,5]:
    #     beta = np.radians(beta_deg)
    #     z0 = np.array([[x0], [y0], [V*np.cos(beta)], [-V*np.sin(beta)]])

    #     t, z = solve_ivp(state_deriv_titan, 0, 3000, 0.1, z0, stop=hit_titan)

    #     plt.plot(z[0]/1e3, z[1]/1e3, label=f'β = {beta_deg}°')


    # ax = plt.gca()
    # ax.set_aspect('equal')            # keeps Titan round
    # ax.set_xlim(-6000, 14000)         # km: from Titan's far side out to the start point
    # ax.set_ylim(-6000, 6000)
    # plt.xlabel('x, km')
    # plt.ylabel('y, km')
    # plt.legend()
    # plt.show()
